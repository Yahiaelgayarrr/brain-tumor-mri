"""Dev-only orientation review grids (D-015: >= 30 dev images per plane) + brain-mask sanity (run P5-LOC-002).

``python -m btmri.location.review --config configs/location.yaml``            primary grids
``python -m btmri.location.review --record``                                  P5.3: primary verdict + supplementary grids;
                                                                              P5.4 (second call): supplementary verdict + summary

Why: "top = anterior/superior" is an assumption about how the slices are stored. It is checked by eye on dev images
before any location text relies on it. The verdict fields are written empty and filled in P5.3.
"""

from __future__ import annotations

import argparse
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from btmri.location.brain import brain_mask_from_processed
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import FIGURES, METRICS

PLANES = {"axial": "ax", "coronal": "co", "sagittal": "sa"}
CLASSES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}
TOP = {"axial": "ANTERIOR", "coronal": "SUPERIOR", "sagittal": "SUPERIOR"}
VERDICT_FIELDS = ("verdict", "n_inconsistent", "inconsistent_tiles", "reviewer", "date")


def sample_dev(meta: pd.DataFrame, per_class: int, seed: int) -> dict[str, pd.DataFrame]:
    """``per_class`` dev images of every class for every plane, reproducible (sorted pool, one seeded generator)."""
    pool = meta[(meta["role"] == "dev") & ~meta["is_excluded"].astype(bool) & ~meta["plane_label_noisy"].astype(bool)]
    rng = np.random.default_rng(seed)
    out = {}
    for plane, code in PLANES.items():
        picks = []
        for cls in CLASSES:
            names = np.sort(
                pool.loc[(pool["plane_code"] == code) & (pool["class_code"] == cls), "basename"].to_numpy(str)
            )
            picks += sorted(rng.choice(names, per_class, replace=False).tolist())
        out[plane] = pool.set_index("basename", drop=False).loc[picks]
    return out


def assert_dev_only(rows: pd.DataFrame, internal_test: set[str]) -> None:
    """Leakage guard (L1): nothing from either test set may be shown."""
    assert (rows["role"] == "dev").all(), "non-dev row in the review sample"
    assert not set(rows["basename"]) & internal_test, "internal-test image in the review sample"
    assert (rows["split"] != "test").all(), "official-test image in the review sample"


def brain_mask_check(dev: pd.DataFrame) -> dict:
    """How far the mask used for location is from the P4 G11 "brain area" (non-zero pixel count), on every dev image."""
    mask_area, nonzero = [], []
    for p in dev["processed_z_path"]:
        img = cv2.imread(str(repo_path(p)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(p)
        mask_area.append(brain_mask_from_processed(img).sum())
        nonzero.append(np.count_nonzero(img))
    a, b = np.asarray(mask_area, float), np.asarray(nonzero, float)
    diff = np.abs(a - b)
    rel = diff / b
    return {
        "role": "dev",
        "n_images": len(a),
        "mask_area_px": {"mean": a.mean(), "median": np.median(a)},
        "nonzero_area_px": {"mean": b.mean(), "median": np.median(b)},
        "abs_diff_px": {"mean": diff.mean(), "median": np.median(diff), "max": diff.max()},
        "abs_diff_pct": {"mean": 100 * rel.mean(), "median": 100 * np.median(rel), "max": 100 * rel.max()},
        "n_over_1pct": int((rel > 0.01).sum()),
    }


def sample_supplementary(
    meta: pd.DataFrame, used: set[str], per_class: int, seed: int
) -> dict[str, dict[str, pd.DataFrame]]:
    """Extra coronal and sagittal dev tiles, tumor and no-tumor apart (A19), never repeating a primary-sample image.

    ``per_class`` tumor images per tumor class and the same total of no-tumor images, per plane.
    """
    pool = meta[
        (meta["role"] == "dev")
        & ~meta["is_excluded"].astype(bool)
        & ~meta["plane_label_noisy"].astype(bool)
        & ~meta["basename"].isin(used)
    ]
    tumor_classes = [c for c in CLASSES if c != "no"]
    groups = {"tumor": [(c, per_class) for c in tumor_classes], "notumor": [("no", per_class * len(tumor_classes))]}
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for plane in ("coronal", "sagittal"):
        out[plane] = {}
        for group, wanted in groups.items():
            picks = []
            for cls, n in wanted:
                keep = (pool["plane_code"] == PLANES[plane]) & (pool["class_code"] == cls)
                names = np.sort(pool.loc[keep, "basename"].to_numpy(str))
                picks += sorted(rng.choice(names, n, replace=False).tolist())
            out[plane][group] = pool.set_index("basename", drop=False).loc[picks]
    return out


def tile_list(rows: pd.DataFrame) -> list[dict]:
    return [
        {"tile": i, "basename": r.basename, "class_code": r.class_code, "fold": int(r.fold)}
        for i, r in enumerate(rows.itertuples(), start=1)
    ]


def draw_grid(plane: str, rows: pd.DataFrame, tile_in: float, dpi: int, path, label: str = "") -> None:
    """6x6 grid of processed images (no mask) with the assumed directions written around every tile."""
    fig, axes = plt.subplots(6, 6, figsize=(6 * (tile_in + 0.45), 6 * (tile_in + 0.7) + 0.9))
    for number, (ax, r) in enumerate(zip(axes.flat, rows.itertuples()), start=1):
        img = cv2.imread(str(repo_path(r.processed_z_path)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(r.processed_z_path)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.02,
            0.98,
            str(number),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=18,
            fontweight="bold",
            color="#F0E442",
            bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.6, "pad": 1},
        )
        ax.set_title(f"↑ assumed {TOP[plane]}", fontsize=9, pad=3)
        ax.set_ylabel("image L", fontsize=9, labelpad=2)
        ax.text(1.02, 0.5, "image R", transform=ax.transAxes, rotation=270, ha="left", va="center", fontsize=9)
        ax.set_xlabel(f"{number}. {r.basename.removesuffix('.jpg')}\n{CLASSES[r.class_code]}", fontsize=7)
    fig.suptitle(
        f"Orientation review, {plane} plane{label}, dev images only (processed 256×256 px)\n"
        f"Assumption under review: image top = {TOP[plane]}",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def apply_verdict(metrics: dict, verdict: dict) -> dict:
    """Copy of ``metrics`` with the written verdict per plane and the escalation note. Tile lists are untouched."""
    out = {**metrics, "escalation": verdict["escalation"]}
    out["planes"] = {
        plane: {**rec, **verdict["planes"][plane], "reviewer": verdict["reviewer"], "date": verdict["date"]}
        for plane, rec in metrics["planes"].items()
    }
    return out


def apply_supplementary_verdict(metrics: dict, verdict: dict) -> dict:
    """Copy of ``metrics`` with the written verdict on every supplementary grid. The reviewed tile lists are untouched."""
    out = {**metrics, "supplementary": {}}
    for plane, groups in metrics["supplementary"].items():
        out["supplementary"][plane] = {}
        for group, rec in groups.items():
            v = verdict["planes"][plane][group]
            names = {t["tile"]: t["basename"] for t in rec["tiles"]}
            for kind in ("inconsistent", "unjudgeable"):
                tiles = v.get(f"{kind}_tiles", [])
                if len(set(tiles)) != v.get(f"n_{kind}", 0) or not set(tiles) <= set(names):
                    raise ValueError(
                        f"{plane}/{group}: {kind} tile list does not match its count or the reviewed tiles"
                    )
            if any(names[t].removesuffix(".jpg") not in v["verdict"] for t in v.get("unjudgeable_tiles", [])):
                raise ValueError(
                    f"{plane}/{group}: the verdict text does not name the unjudgeable tile that was reviewed"
                )
            out["supplementary"][plane][group] = {**rec, **v, "reviewer": verdict["reviewer"], "date": verdict["date"]}
    return out


def _rate(k: int, n: int) -> dict:
    """k of n with the Wilson 95% interval (it stays inside [0, 1] and is usable at k = 0, unlike the normal approximation)."""
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return {"k": k, "n": n, "rate": k / n, "wilson95_lo": float(ci.low), "wilson95_hi": float(ci.high)}


def orientation_summary(metrics: dict) -> dict:
    """Inconsistent tiles per plane and class group (tumor / no-tumor), primary and supplementary grids together."""
    out: dict = {"label": "image-level sample rate, not cluster-adjusted", "planes": {}}
    for plane, primary in metrics["planes"].items():
        out["planes"][plane] = {}
        for group in ("tumor", "notumor"):
            mine = [t["tile"] for t in primary["tiles"] if (t["class_code"] != "no") == (group == "tumor")]
            n, k = len(mine), len(set(mine) & set(primary["inconsistent_tiles"]))
            parts, unjudged = {"primary": [k, n]}, 0
            extra = metrics.get("supplementary", {}).get(plane, {}).get(group)
            if extra:
                parts["supplementary"] = [extra["n_inconsistent"], extra["n_tiles"]]
                n, k = n + extra["n_tiles"], k + extra["n_inconsistent"]
                unjudged = extra.get("n_unjudgeable", 0)
            rec = {**_rate(k, n), "k_n_per_grid": parts, "n_unjudgeable": unjudged}
            if unjudged:
                rec["if_unjudgeable_counted_inconsistent"] = _rate(k + unjudged, n)
            out["planes"][plane][group] = rec
    return out


def record(cfg: dict, out) -> None:
    """Write the verdicts of ``configs/orientation_verdict.yaml`` into the existing review JSON.

    First call (P5.3): primary verdict, and the supplementary grids are drawn with empty verdicts. Second call (P5.4): those
    grids have been reviewed, so they are NOT re-sampled or re-drawn; their verdicts and the combined summary are added.
    """
    old = json.loads(out.read_text())
    done = old["metrics"].get("supplementary", {})
    if any(g[f] is not None for p in done.values() for g in p.values() for f in VERDICT_FIELDS):
        raise SystemExit(f"{out.name} already holds a supplementary verdict; refusing to overwrite it")
    verdict = load_config(repo_path("configs/orientation_verdict.yaml"))
    metrics = apply_verdict(old["metrics"], verdict)
    provenance = {k: old[k] for k in ("timestamp", "git_hash", "git_dirty", "code_hash")}
    metrics.setdefault("primary_grids_provenance", provenance)
    artifacts = list(old["artifacts"])
    if done:
        metrics.setdefault("supplementary_grids_provenance", provenance)
        metrics = apply_supplementary_verdict(metrics, verdict["supplementary"])
        metrics["summary"] = orientation_summary(metrics)
    else:
        draw_supplementary(cfg, metrics, artifacts)
    write_metrics_json(
        out,
        run_id="P5-LOC-002",
        phase=5,
        task="LOC",
        cfg={**cfg, "orientation_verdict": verdict},
        metrics=metrics,
        artifacts=artifacts,
        split="dev",
    )
    print("wrote", out.name)


def draw_supplementary(cfg: dict, metrics: dict, artifacts: list[str]) -> None:
    """Sample and draw the A19 supplementary grids, adding them (verdicts empty) to ``metrics`` and ``artifacts``."""
    meta = pd.read_parquet(
        repo_path(cfg["paths"]["metadata_parquet"]),
        columns=[
            "basename",
            "split",
            "role",
            "fold",
            "plane_code",
            "class_code",
            "processed_z_path",
            "is_excluded",
            "plane_label_noisy",
        ],
    )
    internal_test = set(pd.read_csv(repo_path(cfg["paths"]["internal_test_csv"]))["basename"])
    used = {t["basename"] for p in metrics["planes"].values() for t in p["tiles"]}
    rc = cfg["review"]
    per_class = 12  # A19 / P5.3: 12 per tumor class and 36 no-tumor per plane
    supplementary = {}
    for plane, groups in sample_supplementary(meta, used, per_class, cfg["seed"]).items():
        supplementary[plane] = {}
        for group, rows in groups.items():
            assert_dev_only(rows, internal_test)
            assert not set(rows["basename"]) & used, "primary-sample image in the supplementary sample"
            path = FIGURES / f"p5_orientation_review_{plane}_supp_{group}.png"
            label = f", supplementary {'tumor' if group == 'tumor' else 'no-tumor'} sample"
            draw_grid(plane, rows, rc["tile_inches"], rc["dpi"], path, label)
            artifacts += [a for a in [f"reports/figures/{path.name}"] if a not in artifacts]
            supplementary[plane][group] = {
                "n_tiles": len(rows),
                "assumed_top": TOP[plane],
                "tiles": tile_list(rows),
                **{f: None for f in VERDICT_FIELDS},
            }
    metrics["supplementary"] = supplementary
    metrics["supplementary_sample_rule"] = (
        f"same pool as the primary sample minus every basename already in it; coronal and sagittal; {per_class} per tumor class "
        f"and {3 * per_class} no-tumor per plane, drawn without replacement from the name-sorted pool, seed {cfg['seed']}; "
        "dev-only assert passed"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/location.yaml")
    ap.add_argument("--record", action="store_true", help="record the verdict and draw the supplementary grids")
    args = ap.parse_args()
    cfg = load_config(repo_path(args.config))
    out = METRICS / "p5_orientation_review.json"
    if args.record:
        record(cfg, out)
        return
    if out.exists():
        old = json.loads(out.read_text())["metrics"]["planes"]
        if any(p[f] is not None for p in old.values() for f in VERDICT_FIELDS):
            raise SystemExit(f"{out.name} already holds a review verdict; refusing to overwrite it")

    meta = pd.read_parquet(
        repo_path(cfg["paths"]["metadata_parquet"]),
        columns=[
            "basename",
            "split",
            "role",
            "fold",
            "plane_code",
            "class_code",
            "processed_z_path",
            "is_excluded",
            "plane_label_noisy",
        ],
    )
    internal_test = set(pd.read_csv(repo_path(cfg["paths"]["internal_test_csv"]))["basename"])
    dev = meta[meta["role"] == "dev"]
    assert_dev_only(dev, internal_test)

    check = brain_mask_check(dev)
    print(
        f"brain mask vs non-zero count on {check['n_images']} dev images: mean abs diff "
        f"{check['abs_diff_px']['mean']:.1f} px = {check['abs_diff_pct']['mean']:.3f}%"
    )
    if check["abs_diff_pct"]["mean"] > 100 * cfg["brain_check_max_mean_rel_diff"]:
        raise SystemExit("mean brain-area difference above the limit: stop and ask")

    rc = cfg["review"]
    planes, artifacts = {}, [f"reports/metrics/{out.name}"]
    for plane, rows in sample_dev(meta, rc["per_class"], cfg["seed"]).items():
        assert_dev_only(rows, internal_test)
        path = FIGURES / f"p5_orientation_review_{plane}.png"
        draw_grid(plane, rows, rc["tile_inches"], rc["dpi"], path)
        artifacts.append(f"reports/figures/{path.name}")
        planes[plane] = {
            "n_tiles": len(rows),
            "assumed_top": TOP[plane],
            "tiles": tile_list(rows),
            **{f: None for f in VERDICT_FIELDS},
        }
    metrics = {
        "sample_rule": f"role == dev, not excluded, plane_label_noisy False; {rc['per_class']} per class per plane, "
        f"drawn without replacement from the name-sorted pool, seed {cfg['seed']}",
        "dev_only_assert": "passed (no basename in internal_test.csv, none with split == test)",
        "planes": planes,
        "brain_mask_check": check,
    }
    write_metrics_json(
        out, run_id="P5-LOC-002", phase=5, task="LOC", cfg=cfg, metrics=metrics, artifacts=artifacts, split="dev"
    )
    print("wrote", ", ".join(artifacts))


if __name__ == "__main__":
    main()
