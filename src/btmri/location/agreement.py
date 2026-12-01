"""Does location text from the PREDICTED mask say the same as from the ground-truth mask? (run P5-LOC-003)

``python -m btmri.location.agreement [--config configs/location.yaml]``

*Agreement* = the share of images where both masks give the same word. Internal-test tumor images only, from files that earlier
``--final`` runs saved: no model is built or run, and nothing is chosen or tuned here (CLAUDE.md L1). Because both texts come from
the same image, a rotated image rotates both: this measures the effect of segmentation errors, not whether the words are right.

Rows: ``primary`` (segmenter alone, filename plane), ``pipeline`` (A15 classifier gate), ``predicted_plane`` (P3-PLN-002 plane for
the predicted-mask text; the ground-truth text keeps the filename plane).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torch import nn

from btmri.eval.bootstrap import cluster_bootstrap
from btmri.eval.pipeline import check_masks
from btmri.eval.seg_metrics import TUMOR_CLASSES, dice, remove_small_components
from btmri.eval.seg_predict import load_masks
from btmri.location.brain import brain_mask_from_processed
from btmri.location.describe import describe_location
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import FIGURES, METRICS, MODELS, REPORTS

RUN_ID, SEG_RUN, CLS_RUN, PLN_RUN = "P5-LOC-003", "P4-SEG-005", "P3-CLS-006", "P3-PLN-002"
EXPECTED_N_TUMOR, EXPECTED_MEAN_DICE, EXPECTED_EMPTY = 779, 0.8611, 5
EXPECTED_POST = {"threshold": 0.5, "min_area": 42}
GATE = 0.5  # A15: calibrated P(tumor) >= 0.5
PLANE_CODES = ("ax", "co", "sa")
PLANE_NAMES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
NEAR = 0.05  # "close to the cut" for the descriptive boundary analysis
N_BOOT, SEED, CLUSTER = 1000, 42, "split_group"
# attribute -> (planes it exists in, ground-truth quantity compared with a cut, config key of the cut)
ATTRIBUTES = {
    "side": (("ax", "co"), "dx_norm", "midline_band"),
    "centrality": (PLANE_CODES, "centrality_ratio", "central_cut"),
    "vertical": (PLANE_CODES, "dy_norm", "vertical_band"),
    "horizontal": (("sa",), "dx_norm", "midline_band"),
}
JOINT = ("side", "centrality", "vertical")  # on sagittal slices side is "not applicable" on both sides
CONTINUOUS = ("centroid_px", "centroid_pct_width", "bbox_iou", "area_pct_diff")
VERTICAL_ORDER = {"anterior": 0, "superior": 0, "mid": 1, "posterior": 2, "inferior": 2}
NOTE = (
    "GT and predicted text come from the same image, so orientation errors (P5 orientation review) do not affect agreement; "
    "they affect correctness of the words, reviewed separately."
)


@contextlib.contextmanager
def no_model():
    """Fail if any torch module is constructed inside the block. Why: this analysis must not be able to make a new pass."""
    original = nn.Module.__init__

    def refuse(self, *args, **kwargs):
        raise AssertionError(f"torch model construction in a saved-files analysis: {type(self).__name__}")

    nn.Module.__init__ = refuse
    try:
        yield
    finally:
        nn.Module.__init__ = original


def bbox_iou(a: list[int], b: list[int]) -> float:
    """IoU of two boxes [x0, y0, x1, y1] whose corners are pixels inside the box (so width = x1 - x0 + 1)."""
    w = min(a[2], b[2]) - max(a[0], b[0]) + 1
    h = min(a[3], b[3]) - max(a[1], b[1]) + 1
    inter = max(w, 0) * max(h, 0)
    area = sum((c[2] - c[0] + 1) * (c[3] - c[1] + 1) for c in (a, b))
    return inter / (area - inter)


def _word(info: dict, attribute: str) -> str:
    """The compared label; "mid (...)" is shortened. None (no such attribute in this plane) becomes "n/a"."""
    value = info.get(attribute)
    if value is None:
        return "n/a"
    return "mid" if value.startswith("mid (") else value


def compare(
    gt: np.ndarray,
    pred: np.ndarray,
    brain: np.ndarray,
    plane_gt: str,
    plane_pred: str,
    cfg: dict,
    gated_out: bool = False,
) -> dict:
    """One image: both descriptions and how they differ. A missed tumor has no predicted words, so it is only counted."""
    g = describe_location(gt, brain, plane_gt, cfg)
    if g["empty"]:
        raise ValueError("empty ground-truth mask on a tumor image")
    p = describe_location(np.zeros_like(pred) if gated_out else pred, brain, plane_pred, cfg)
    row = {"missed": p["empty"], "gated_out": gated_out, "plane_wrong": plane_gt != plane_pred}
    row.update({f"gt_{k}": g[k] for k in ("dx_norm", "dy_norm", "centrality_ratio")})
    for name in ATTRIBUTES:
        row[f"gt_{name}"] = _word(g, name)
        row[f"pred_{name}"] = "n/a" if p["empty"] else _word(p, name)
    for name, (planes, _, _) in ATTRIBUTES.items():
        applies = plane_gt in planes and not p["empty"]
        row[f"agree_{name}"] = float(row[f"gt_{name}"] == row[f"pred_{name}"]) if applies else np.nan
    row["agree_joint"] = np.nan if p["empty"] else float(all(row[f"gt_{a}"] == row[f"pred_{a}"] for a in JOINT))
    if p["empty"]:
        row.update({k: np.nan for k in (*CONTINUOUS, "n_components_equal")})
        return row
    dist = float(np.hypot(p["centroid"][0] - g["centroid"][0], p["centroid"][1] - g["centroid"][1]))
    row.update(
        centroid_px=dist,
        centroid_pct_width=100.0 * dist / g["brain_width"],
        bbox_iou=bbox_iou(g["bbox"], p["bbox"]),
        area_pct_diff=abs(p["area_pct_brain"] - g["area_pct_brain"]),
        n_components_equal=float(p["n_components"] == g["n_components"]),
    )
    return row


# ------------------------------------------------------------------ summaries
def _boot(values: pd.Series, d: pd.DataFrame, n_boot: int, stats: dict) -> dict:
    """Each statistic of ``values`` with its cluster-bootstrap interval; images without the value (NaN) are left out."""
    keep = values.notna()
    if not keep.any():
        return {"n": 0, "n_clusters": 0, **{k: None for k in stats}}
    frame = pd.DataFrame({"v": values[keep], CLUSTER: d.loc[keep, CLUSTER]})
    ci = cluster_bootstrap(
        lambda x: {k: f(x["v"].to_numpy(float)) for k, f in stats.items()}, frame, CLUSTER, n_boot, SEED
    )
    return {"n": int(len(frame)), "n_clusters": int(frame[CLUSTER].nunique()), **ci}


def block(d: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """All numbers for one group of images. Missed images are counted and excluded from every agreement number."""
    hit = d[~d["missed"]]
    out = {"n_images": int(len(d)), "n_missed": int(d["missed"].sum()), "n_compared": int(len(hit)), "agreement": {}}
    for name in (*ATTRIBUTES, "joint"):
        column = hit[f"agree_{name}"]
        rec = _boot(column, hit, n_boot, {"share": np.mean})
        out["agreement"][name] = {**rec, "k_agree": int(column.sum())}
    out["n_components_equal"] = _boot(hit["n_components_equal"], hit, n_boot, {"share": np.mean})
    stats = {"mean": np.mean, "median": np.median}
    out["continuous"] = {}
    for name in CONTINUOUS:
        rec = _boot(hit[name], hit, n_boot, stats)
        q25, q75 = np.percentile(hit[name], [25, 75]) if len(hit) else (np.nan, np.nan)
        out["continuous"][name] = {**rec, "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25)}
    return out


def confusion(d: pd.DataFrame, attribute: str) -> dict:
    """Counts with ground truth as rows and prediction as columns, over compared images where the attribute exists."""
    x = d[d[f"agree_{attribute}"].notna()]
    labels = sorted(
        set(x[f"gt_{attribute}"]) | set(x[f"pred_{attribute}"]), key=lambda v: (VERTICAL_ORDER.get(v, 9), v)
    )
    table = pd.crosstab(x[f"gt_{attribute}"], x[f"pred_{attribute}"]).reindex(
        index=labels, columns=labels, fill_value=0
    )
    return {"labels": labels, "counts_gt_rows_pred_cols": table.to_numpy(int).tolist(), "n": int(len(x))}


def boundary(d: pd.DataFrame, cfg: dict) -> dict:
    """Do disagreements sit near a cut? Share of disagreeing images whose GT value is within NEAR of the cut, next to the
    same share over all compared images (the base rate), without which the first number cannot be read."""
    out = {"near_distance": NEAR}
    for name, (_, quantity, key) in ATTRIBUTES.items():
        x = d[d[f"agree_{name}"].notna()]
        value = x[f"gt_{quantity}"].astype(float)
        value = value if quantity == "centrality_ratio" else value.abs()
        near = (value - cfg[key]).abs() <= NEAR + 1e-12
        wrong = x[f"agree_{name}"] == 0
        out[name] = {
            "quantity": quantity,
            "cut": cfg[key],
            "n_compared": int(len(x)),
            "n_disagree": int(wrong.sum()),
            "n_disagree_near_cut": int((near & wrong).sum()),
            "share_disagree_near_cut": float(near[wrong].mean()) if wrong.any() else None,
            "n_all_near_cut": int(near.sum()),
            "share_all_near_cut": float(near.mean()) if len(x) else None,
        }
    return out


def summarize(d: pd.DataFrame, cfg: dict, n_boot: int = N_BOOT) -> dict:
    hit = d[~d["missed"]]
    missed = d[d["missed"]]
    return {
        "overall": block(d, n_boot),
        "per_class": {c: block(d[d["class_code"] == c], n_boot) for c in TUMOR_CLASSES if (d["class_code"] == c).any()},
        "per_plane": {
            PLANE_NAMES[p]: block(d[d["plane_code"] == p], n_boot) for p in PLANE_CODES if (d["plane_code"] == p).any()
        },
        "missed": {
            "n": int(len(missed)),
            "n_gated_out": int(missed["gated_out"].sum()),
            "n_empty_mask_not_gated": int((~missed["gated_out"]).sum()),
            "by_class": {c: int((missed["class_code"] == c).sum()) for c in TUMOR_CLASSES},
            "by_plane": {PLANE_NAMES[p]: int((missed["plane_code"] == p).sum()) for p in PLANE_CODES},
            "images": sorted(missed["image_id"]),
        },
        "confusion": {
            name: {
                "overall": confusion(hit, name),
                **{PLANE_NAMES[p]: confusion(hit[hit["plane_code"] == p], name) for p in planes},
            }
            for name, (planes, _, _) in ATTRIBUTES.items()
        },
        "boundary": boundary(hit, cfg),
    }


# ------------------------------------------------------------------ inputs
def gate_open(cls: pd.DataFrame) -> dict[str, bool]:
    """A15 gate per image from the saved calibrated probabilities; must equal the saved P3 decision column."""
    says = (1.0 - cls["prob_no"].to_numpy(float)) >= GATE
    if not (says == (cls["pred_threshold"] != "no").to_numpy()).all():
        raise RuntimeError("P(tumor) >= 0.5 differs from the saved pred_threshold column: stop and ask")
    return dict(zip(cls["image_id"], says.tolist()))


def compare_all(
    items: list[dict], cfg: dict, gate: dict[str, bool] | None = None, planes: dict[str, str] | None = None
) -> pd.DataFrame:
    """One row per image. ``gate`` closes images the classifier calls no tumor; ``planes`` replaces the plane used for the
    predicted-mask text (images without a saved plane prediction are left out of that row)."""
    rows = []
    for it in items:
        name = it["image_id"]
        if planes is not None and name not in planes:
            continue
        plane_pred = it["plane_code"] if planes is None else planes[name]
        res = compare(
            it["gt"],
            it["pred"],
            it["brain"],
            it["plane_code"],
            plane_pred,
            cfg,
            gated_out=gate is not None and not gate[name],
        )
        rows.append(
            {
                "image_id": name,
                "class_code": it["class_code"],
                "plane_code": it["plane_code"],
                CLUSTER: it[CLUSTER],
                **res,
            }
        )
    return pd.DataFrame(rows)


def _read_gray(path: str) -> np.ndarray:
    img = cv2.imread(str(repo_path(path)), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def source_paths(cfg: dict, config_path: Path) -> list[Path]:
    pred = REPORTS / "predictions"
    plane = pred / f"{PLN_RUN}_internal_test.parquet"
    return [
        pred / f"{SEG_RUN}_internal_test_seg_masks.npz",
        pred / f"{SEG_RUN}_internal_test_seg.parquet",
        pred / f"{CLS_RUN}_internal_test.parquet",
        *([plane] if plane.exists() else []),
        MODELS / SEG_RUN / "postprocess.json",
        METRICS / "p4_seg_metrics.json",
        repo_path(cfg["paths"]["metadata_parquet"]),
        repo_path(cfg["paths"]["internal_test_csv"]),
        config_path,
    ]


def load_items(cfg: dict) -> tuple[list[dict], dict]:
    """GT, post-processed predicted mask and brain mask of every internal-test tumor image, plus the integrity check."""
    post = json.loads((MODELS / SEG_RUN / "postprocess.json").read_text())
    if {k: post[k] for k in EXPECTED_POST} != EXPECTED_POST:
        raise RuntimeError(f"postprocess.json differs from the frozen choice {EXPECTED_POST}")
    meta = pd.read_parquet(
        repo_path(cfg["paths"]["metadata_parquet"]),
        columns=[
            "basename",
            "role",
            "class_code",
            "plane_code",
            "plane_label_noisy",
            "split_group",
            "mask_path",
            "processed_z_path",
        ],
    )
    internal = set(pd.read_csv(repo_path(cfg["paths"]["internal_test_csv"]))["basename"])
    rows = meta[meta["basename"].isin(internal) & (meta["class_code"] != "no")].sort_values("basename")
    seg = pd.read_parquet(REPORTS / "predictions" / f"{SEG_RUN}_internal_test_seg.parquet")
    saved_tumor = seg[seg["is_tumor"]].set_index("image_id")
    if (
        len(rows) != EXPECTED_N_TUMOR
        or set(rows["basename"]) != set(saved_tumor.index)
        or not (rows["role"] == "internal_test").all()
    ):
        raise RuntimeError(
            f"internal-test tumor population: {len(rows)} rows, expected {EXPECTED_N_TUMOR} matching the predictions"
        )
    raw = load_masks(REPORTS / "predictions" / f"{SEG_RUN}_internal_test_seg_masks.npz")
    check_masks(seg, raw, post["min_area"])  # saved masks are the raw ones the table was computed from

    items, dices = [], []
    for r in rows.itertuples():
        gt = _read_gray(r.mask_path) > 127
        pred = remove_small_components(raw[r.basename], post["min_area"])
        value = dice(pred, gt)
        if abs(value - saved_tumor.at[r.basename, "pp_dice"]) > 1e-9:
            raise RuntimeError(f"{r.basename}: Dice differs from the saved per-image value: stop and ask")
        dices.append(value)
        items.append(
            {
                "image_id": r.basename,
                "class_code": r.class_code,
                "plane_code": r.plane_code,
                CLUSTER: r.split_group,
                "plane_label_noisy": bool(r.plane_label_noisy),
                "gt": gt,
                "pred": pred,
                "brain": brain_mask_from_processed(_read_gray(r.processed_z_path)),
            }
        )
    reference = json.loads((METRICS / "p4_seg_metrics.json").read_text())["metrics"]["sets"]["internal_test"]["rows"][
        "primary"
    ]
    check = {
        "n": len(items),
        "mean_dice": float(np.mean(dices)),
        "p4_mean_dice": reference["dice"]["mean"],
        "n_empty_prediction": int(sum(not i["pred"].any() for i in items)),
        "p4_n_empty_prediction": reference["n_empty_prediction_tumor"],
        "per_image_dice_equal_to_saved": True,
        "postprocess": EXPECTED_POST,
    }
    if (
        round(check["mean_dice"], 4) != EXPECTED_MEAN_DICE
        or round(check["p4_mean_dice"], 4) != EXPECTED_MEAN_DICE
        or check["n_empty_prediction"] != EXPECTED_EMPTY
        or check["p4_n_empty_prediction"] != EXPECTED_EMPTY
    ):
        raise RuntimeError(f"saved masks do not reproduce P4: {check}: stop and ask")
    return items, check


# ------------------------------------------------------------------ figure
def make_figure(m: dict, path: Path) -> None:
    """(A) agreement with intervals, (B) centroid distances, (C) side and vertical confusion matrices; from the JSON metrics."""
    primary = m["rows"]["primary"]
    fig = plt.figure(figsize=(16, 10.5), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1])
    ax = fig.add_subplot(grid[0, :3])
    names = ["side", "centrality", "vertical", "horizontal", "joint"]
    labels = [
        "side\n(axial, coronal)",
        "central /\nperipheral",
        "vertical",
        "horizontal\n(sagittal only)",
        "side + central +\nvertical together",
    ]
    groups = [
        ("overall", primary["overall"], "#000000"),
        ("axial", primary["per_plane"]["axial"], "#0072B2"),
        ("coronal", primary["per_plane"]["coronal"], "#E69F00"),
        ("sagittal", primary["per_plane"]["sagittal"], "#009E73"),
    ]
    width = 0.2
    lowest = 1.0
    for i, (group, rec, color) in enumerate(groups):
        for j, name in enumerate(names):
            a = rec["agreement"][name]
            if not a["n"]:
                continue
            s = a["share"]
            xpos = j + (i - 1.5) * width
            ax.bar(xpos, s["point"], width, color=color, label=group if name == "centrality" else None)
            ax.errorbar(
                xpos, s["point"], yerr=[[s["point"] - s["lo"]], [s["hi"] - s["point"]]], color="#D55E00", capsize=3
            )
            ax.text(
                xpos,
                0.03,
                f"{s['point']:.2f}  n={a['n']}",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=8,
                color="white",
            )
            lowest = min(lowest, s["lo"])
    ax.set_xticks(range(len(names)), labels)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("agreement with ground-truth words (share, 0 to 1)")
    ax.set_xlabel("location attribute")
    ax.set_title("A. Agreement per attribute (bars), 95% cluster-bootstrap CI (red)")
    ax.legend(ncols=4, loc="upper center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = fig.add_subplot(grid[0, 3])
    values = np.asarray(m["histogram_centroid_pct_width"], float)
    ax.hist(values, bins=np.arange(0, np.ceil(values.max()) + 1, 1.0), color="#0072B2")
    ax.set_yscale("log")
    median = primary["overall"]["continuous"]["centroid_pct_width"]["median"]["point"]
    ax.axvline(median, color="#D55E00", linestyle="--", label=f"median {median:.2f}%")
    ax.set_xlabel("centroid distance (% of brain width)")
    ax.set_ylabel("images (count, log scale)")
    ax.set_title(f"B. Centroid distance, n = {len(values)}")
    ax.legend(fontsize=9)

    panels = [
        ("side", "overall", "side, axial + coronal"),
        ("vertical", "axial", "vertical, axial"),
        ("vertical", "coronal", "vertical, coronal"),
        ("vertical", "sagittal", "vertical, sagittal"),
    ]
    for k, (attribute, group, title) in enumerate(panels):
        ax = fig.add_subplot(grid[1, k])
        c = primary["confusion"][attribute][group]
        counts = np.asarray(c["counts_gt_rows_pred_cols"])
        share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        ticks = [v.replace("image_", "image ") for v in c["labels"]]
        ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
        ax.set_yticks(range(len(ticks)), ticks, fontsize=8)
        for r in range(len(ticks)):
            for q in range(len(ticks)):
                ax.text(
                    q,
                    r,
                    int(counts[r, q]),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if share[r, q] > 0.5 else "black",
                )
        ax.set_xlabel("from predicted mask (label)")
        ax.set_ylabel("from ground-truth mask (label)")
        ax.set_title(f"C{k + 1}. {title} (n = {c['n']}, counts)", fontsize=10)
    fig.colorbar(image, ax=fig.axes[-4:], shrink=0.8, label="share of the ground-truth row")
    missed = primary["missed"]
    by_class = ", ".join(f"{c} {n}" for c, n in missed["by_class"].items())
    fig.suptitle(
        f"Location from predicted vs ground-truth masks, internal-test tumor images (n = {primary['overall']['n_images']})\n"
        f"{missed['n']} missed tumors (empty predicted mask: {by_class}) are counted here and excluded from all panels",
        fontsize=13,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ build
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/location.yaml")
    config_path = repo_path(ap.parse_args(argv).config)
    cfg = load_config(config_path)
    if cfg["sagittal_anterior_side"] is not None:
        raise RuntimeError("sagittal_anterior_side must stay null (P5 orientation verdict)")
    pred_dir = REPORTS / "predictions"
    with no_model():
        items, check = load_items(cfg)
        gate = gate_open(pd.read_parquet(pred_dir / f"{CLS_RUN}_internal_test.parquet"))
        frames = {"primary": compare_all(items, cfg), "pipeline": compare_all(items, cfg, gate=gate)}
        rows = {name: summarize(frame, cfg) for name, frame in frames.items()}
        plane_file = pred_dir / f"{PLN_RUN}_internal_test.parquet"
        if plane_file.exists():
            pln = pd.read_parquet(plane_file)
            frame = compare_all(items, cfg, planes=dict(zip(pln["image_id"], pln["pred_argmax"])))
            left_out = [i for i in items if i["image_id"] not in set(frame["image_id"])]
            rows["predicted_plane"] = {
                **summarize(frame, cfg),
                "n_plane_wrong": int(frame["plane_wrong"].sum()),
                "n_without_saved_plane_prediction": len(left_out),
                "n_of_those_plane_label_noisy": sum(i["plane_label_noisy"] for i in left_out),
            }
        else:
            rows["predicted_plane"] = "not available"

    sources = source_paths(cfg, config_path)
    root = repo_path(".").resolve()
    histogram = frames["primary"].loc[~frames["primary"]["missed"], "centroid_pct_width"].tolist()
    metrics = {
        "set": "internal_test",
        "inference_run": False,
        "segmenter_run_id": SEG_RUN,
        "classifier_run_id": CLS_RUN,
        "plane_run_id": PLN_RUN,
        "note": NOTE,
        "row_definitions": {
            "primary": "predicted vs GT mask, filename plane for both",
            "pipeline": "A15 gate (calibrated P(tumor) >= 0.5); gated images count as missed",
            "predicted_plane": "predicted-mask text uses the P3-PLN-002 plane, GT text the filename plane; "
            "no classifier gate; grouped by filename plane",
        },
        "definitions": {
            "agreement": "exact label match on non-missed images",
            "joint": "side, centrality and vertical all equal (sagittal: side is 'not applicable' on both sides)",
            "missed": "GT non-empty, predicted mask empty",
            "centroid_pct_width": "centroid distance / brain width of the same slice, in %",
            "area_pct_diff": "absolute difference of tumor area as % of brain area, in percentage points",
            "boundary": f"GT value within {NEAR} of its cut",
        },
        "bootstrap": {"n_resamples": N_BOOT, "seed": SEED, "level": 0.95, "cluster_col": CLUSTER},
        "mask_check": check,
        "n_plane_label_noisy": sum(i["plane_label_noisy"] for i in items),
        "rows": rows,
        "histogram_centroid_pct_width": histogram,
        "sources_sha256": {
            str(p.resolve().relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
    }
    out, figure = METRICS / "p5_location_agreement.json", FIGURES / "p5_location_agreement.png"
    write_metrics_json(
        out,
        run_id=RUN_ID,
        phase=5,
        task="LOC",
        cfg=cfg,
        metrics=metrics,
        artifacts=[f"reports/metrics/{out.name}", f"reports/figures/{figure.name}"],
        split="internal_test (headline, D-018)",
    )
    make_figure(json.loads(out.read_text())["metrics"], figure)
    o = rows["primary"]["overall"]
    print(check)
    for name, a in o["agreement"].items():
        s = a["share"]
        print(f"{name}: {s['point']:.4f} [{s['lo']:.4f}, {s['hi']:.4f}] n={a['n']}")


if __name__ == "__main__":
    main()
