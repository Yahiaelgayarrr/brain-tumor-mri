"""Score saved Grad-CAM maps against the expert masks and against trivial baselines (D-016; run P5-XAI-004 val, -005 internal-test).

``python -m btmri.xai.evaluate --config configs/xai.yaml --split val``              dev rehearsal of the identical code
``python -m btmri.xai.evaluate --config configs/xai.yaml --split internal_test``   reads the maps the one ``--final`` run saved

A heatmap is only evidence if it lands on the tumor more often than a guess that never looked at the model. Three such guesses are
scored on the same images, and every Grad-CAM number is reported next to them with the per-image paired difference.

Metrics (pre-registered; nothing here is fitted or chosen):

* *pointing game, strict*: the map's first maximum (row-major) is inside the binarized mask;
* *pointing game, 15 px*: that maximum is at most 15 px (Euclidean) from the nearest mask pixel;
* *energy in mask*: sum(map x mask) / sum(map) over the whole image. An all-zero map is a miss with energy 0.

Baselines: the brain-centroid point; a Gaussian centred there, times the brain mask (sigma = 0.5 r_eq, sensitivity 0.25 and 1.0); a
uniform map over the brain, whose pointing values are the analytic hit probability of a random brain pixel.

No model is built or run: the module reads npz, masks and processed images, and refuses to construct a torch module.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from torch import nn

from btmri.eval import gate
from btmri.eval.bootstrap import cluster_bootstrap
from btmri.eval.seg_metrics import TERTILES, TUMOR_CLASSES, size_tertile
from btmri.location.brain import brain_mask_from_processed
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import METRICS, MODELS, REPORTS
from btmri.xai.gradcam import argmax_xy, upsample

SIZE = 256
MASK_THRESHOLD = 127
SPLITS = ("val", "internal_test")
PRIMARY = "layer4_bf16"
# row name -> npz field. The order is the reporting order; the first one is the primary row everywhere.
ROWS = {
    PRIMARY: "layer4_low_bf16",
    "layer4_fp32": "layer4_low",
    "layer3_bf16": "layer3_low_bf16",
    "layer3_fp32": "layer3_low",
}
METRIC_KEYS = ("pointing_strict", "pointing_15px", "energy")
CENTRE, UNIFORM = "centre_point", "uniform_brain"
PLANE_NAMES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
SMALL_N = 30
UNSTABLE_LABEL = "precision-unstable on val: median Spearman {:.2f}"


def gaussian_name(sigma_r: float) -> str:
    return f"gaussian_{sigma_r}r"


@contextlib.contextmanager
def no_model():
    """Fail if any torch module is constructed inside the block. Why: scoring must not be able to make a new pass."""
    original = nn.Module.__init__

    def refuse(self, *args, **kwargs):
        raise AssertionError(f"torch model construction in a saved-files analysis: {type(self).__name__}")

    nn.Module.__init__ = refuse
    try:
        yield
    finally:
        nn.Module.__init__ = original


# ------------------------------------------------------------------ per-image geometry and scores
def head_geometry(image: np.ndarray) -> dict:
    """Brain (head) mask of a processed image with its equivalent radius and its centroid rounded to the nearest pixel."""
    brain = brain_mask_from_processed(image)
    ys, xs = np.nonzero(brain)
    return {
        "brain": brain,
        "area": int(len(xs)),
        "r_eq": math.sqrt(len(xs) / math.pi),
        "centre_xy": (int(math.floor(xs.mean() + 0.5)), int(math.floor(ys.mean() + 0.5))),
    }


def mask_distance(gt: np.ndarray) -> np.ndarray:
    """Euclidean distance in px from every pixel to the nearest mask pixel (0 inside the mask)."""
    if not gt.any():
        raise ValueError("empty ground-truth mask on a tumor image")
    return ndimage.distance_transform_edt(~gt)


def score_map(up: np.ndarray, gt: np.ndarray, distance: np.ndarray, tolerance_px: float) -> dict:
    """Pointing game and energy of one upsampled map. All-zero map: miss, energy 0, no argmax."""
    zero = not up.any()
    x, y = (int(v) for v in argmax_xy(up[None])[0])
    total = float(up.sum(dtype=np.float64))
    return {
        "pointing_strict": 0.0 if zero else float(gt[y, x]),
        "pointing_15px": 0.0 if zero else float(distance[y, x] <= tolerance_px),
        "energy": 0.0 if zero else float(up[gt].sum(dtype=np.float64)) / total,
        "all_zero": bool(zero),
        "tied_max": bool(not zero and int((up == up[y, x]).sum()) > 1),
        "x": x,
        "y": y,
    }


def gaussian_map(brain: np.ndarray, centre_xy: tuple[int, int], sigma: float) -> np.ndarray:
    """exp(-d^2 / 2 sigma^2) around the centre, kept inside the brain."""
    yy, xx = np.mgrid[0 : brain.shape[0], 0 : brain.shape[1]]
    d2 = (xx - centre_xy[0]) ** 2 + (yy - centre_xy[1]) ** 2
    return np.exp(-d2 / (2.0 * sigma**2)) * brain


def baseline_scores(
    gt: np.ndarray, distance: np.ndarray, head: dict, sigmas_r: list[float], tolerance_px: float
) -> dict:
    """The three guesses on one tumor image. A point has no energy; a Gaussian's pointing is its centre, i.e. the centre point."""
    cx, cy = head["centre_xy"]
    brain = head["brain"]
    point = {"pointing_strict": float(gt[cy, cx]), "pointing_15px": float(distance[cy, cx] <= tolerance_px)}
    out = {CENTRE: dict(point)}
    for s in sigmas_r:
        g = gaussian_map(brain, (cx, cy), s * head["r_eq"])
        out[gaussian_name(s)] = {**point, "energy": float(g[gt].sum() / g.sum())}
    share = float((gt & brain).sum() / head["area"])
    out[UNIFORM] = {
        "pointing_strict": share,
        "pointing_15px": float(((distance <= tolerance_px) & brain).sum() / head["area"]),
        "energy": share,
    }
    return out


def score_table(
    low: np.ndarray, masks: list[np.ndarray], distances: list[np.ndarray], tolerance_px: float, chunk: int = 64
) -> pd.DataFrame:
    """One row of scores per tumor image from its low-resolution (pre-ReLU) map."""
    rows = []
    for start in range(0, len(low), chunk):
        ups = upsample(low[start : start + chunk])
        rows += [score_map(up, masks[start + k], distances[start + k], tolerance_px) for k, up in enumerate(ups)]
    return pd.DataFrame(rows)


def paired_columns(cam: pd.DataFrame, baselines: list[dict]) -> pd.DataFrame:
    """``cam__m``, ``<baseline>__m`` and ``diff__<baseline>__m`` = CAM - baseline per image, plus the energy ratio to uniform."""
    out = {f"cam__{m}": cam[m].to_numpy(float) for m in METRIC_KEYS}
    for name in baselines[0]:
        for m in baselines[0][name]:
            values = np.array([b[name][m] for b in baselines], float)
            out[f"{name}__{m}"] = values
            out[f"diff__{name}__{m}"] = out[f"cam__{m}"] - values
    uniform = out[f"{UNIFORM}__energy"]
    out["ratio_energy_vs_uniform"] = np.divide(
        out["cam__energy"], uniform, out=np.full(len(uniform), np.nan), where=uniform > 0
    )
    return pd.DataFrame(out)


# ------------------------------------------------------------------ summaries
def group_summary(d: pd.DataFrame, n_boot: int, seed: int, cluster_col: str = "split_group") -> dict:
    """Means with cluster-bootstrap intervals for CAM, every baseline and every paired difference, on one group of images."""
    if not len(d):
        return {"n": 0, "n_clusters": 0, "small_n": True}
    columns = [c for c in d.columns if c.startswith(("cam__", "diff__", f"{CENTRE}__", "gaussian_", f"{UNIFORM}__"))]
    values = d[columns].to_numpy(float)
    ratio = d["ratio_energy_vs_uniform"].to_numpy(float)
    frame = pd.DataFrame({cluster_col: d[cluster_col].to_numpy(), "_i": np.arange(len(d))})

    def fn(x: pd.DataFrame) -> dict[str, float]:
        i = x["_i"].to_numpy()
        out = dict(zip(columns, values[i].mean(axis=0)))
        r = ratio[i]
        r = r[~np.isnan(r)]
        out["median_ratio"] = float(np.median(r)) if len(r) else float("nan")
        return out

    ci = cluster_bootstrap(fn, frame, cluster_col, n_boot, seed)
    out = {
        "n": int(len(d)),
        "n_clusters": int(d[cluster_col].nunique()),
        "small_n": len(d) < SMALL_N,
        "n_all_zero": int(d["all_zero"].sum()),
        "n_tied_max": int(d["tied_max"].sum()),
        "n_hits": {m: int(d[f"cam__{m}"].sum()) for m in ("pointing_strict", "pointing_15px")},
        "cam": {},
        "baselines": {},
        "paired_difference_cam_minus": {},
        "median_ratio_cam_energy_over_uniform": ci["median_ratio"],
        "n_ratio_undefined": int(np.isnan(ratio).sum()),
    }
    for key, rec in ci.items():
        parts = key.split("__")
        if parts[0] == "cam":
            out["cam"][parts[1]] = rec
        elif parts[0] == "diff":
            out["paired_difference_cam_minus"].setdefault(parts[1], {})[parts[2]] = rec
        elif len(parts) == 2:
            out["baselines"].setdefault(parts[0], {})[parts[1]] = rec
    return out


def groups_of(d: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame] | pd.DataFrame]:
    """The pre-registered breakdowns of the tumor images."""
    ok = d["correct"].to_numpy(bool)
    return {
        "overall": d,
        "correct": d[ok],
        "misclassified": d[~ok],
        "per_class": {c: d[d["class_true"] == c] for c in TUMOR_CLASSES},
        "per_class_correctness": {
            c: {"correct": d[ok & (d["class_true"] == c)], "misclassified": d[~ok & (d["class_true"] == c)]}
            for c in TUMOR_CLASSES
        },
        "per_plane": {name: d[d["plane_code"] == code] for code, name in PLANE_NAMES.items()},
        "per_size_tertile": {t: d[d["size_tertile"] == t] for t in TERTILES},
    }


def summarize(d: pd.DataFrame, n_boot: int, seed: int) -> dict:
    def walk(node):
        return (
            group_summary(node, n_boot, seed)
            if isinstance(node, pd.DataFrame)
            else {k: walk(v) for k, v in node.items()}
        )

    return {k: walk(v) for k, v in groups_of(d).items()}


def headline(row: dict, primary_sigma: float) -> dict:
    """The compact block: primary row, overall and per true class x correctness, CAM next to the three baselines."""
    keep = (CENTRE, gaussian_name(primary_sigma), UNIFORM)

    def compact(block: dict) -> dict:
        if not block["n"]:
            return {"n": 0}
        return {
            "n": block["n"],
            "n_clusters": block["n_clusters"],
            "small_n": block["small_n"],
            "cam": block["cam"],
            "baselines": {b: block["baselines"][b] for b in keep},
            "paired_difference_cam_minus": {b: block["paired_difference_cam_minus"][b] for b in keep},
        }

    groups = {
        "overall": compact(row["overall"]),
        "correct": compact(row["correct"]),
        "misclassified": compact(row["misclassified"]),
    }
    for c in TUMOR_CLASSES:
        for state, block in row["per_class_correctness"][c].items():
            groups[f"{c}_{state}"] = compact(block)
    return {
        "row": PRIMARY,
        "row_role": "primary (layer4, bf16)",
        "note": "centre_point has no energy; the Gaussian's pointing values are the centre point's (same peak).",
        "groups": groups,
    }


def uniform_flag(row: dict) -> dict:
    """Flag (not a stop): the primary overall CAM - uniform energy interval includes or lies below 0."""
    diff = row["overall"]["paired_difference_cam_minus"][UNIFORM]["energy"]
    return {
        "flag": "CAM does not beat uniform on energy-in-mask",
        "raised": bool(diff["lo"] <= 0),
        "rule": "primary row, overall: 95% CI of the paired difference CAM - uniform includes or is below 0",
        "paired_difference": diff,
    }


# ------------------------------------------------------------------ inputs
def map_files(cfg: dict, split: str) -> tuple[Path, Path]:
    """(npz, integrity JSON) of the run that saved this split's maps."""
    gc = cfg["gradcam"]
    run_id = gc["run_id"] if split == "val" else gc["internal_test_run_id"]
    return REPORTS / "predictions" / f"{run_id}_{split}_cam.npz", METRICS / f"{run_id}.json"


def check_integrity(npz: dict, integrity: dict, expected_n: int) -> dict:
    """Scoring is refused unless the maps come from the evaluated model and its bf16 decisions equal the saved ones."""
    m = integrity["metrics"]
    differ = m["bf16_vs_saved_decision"]["n_differ"]
    if differ != 0:
        raise RuntimeError(f"{differ} bf16 decisions differ from the saved ones: stop and ask before scoring")
    names = [str(n) for n in npz["basenames"]]
    if len(names) != expected_n or len(set(names)) != expected_n or m["n"] != expected_n:
        raise RuntimeError(f"{len(names)} maps, expected {expected_n}")
    if str(npz["model_sha256"]) != m["checkpoint_sha256"] or str(npz["library_version"]) != m["library_version"]:
        raise RuntimeError("npz and integrity JSON disagree on the model or library: stop and ask")
    return {
        "maps_run_id": integrity["run_id"],
        "n": expected_n,
        "bf16_decisions_differ_from_saved": differ,
        "fp32_decisions_differ_from_saved": m["fp32_vs_saved_decision"]["n_differ"],
        "library_equality_max_abs_diff": m["library_equality"]["max_abs_diff"],
        "model_sha256": m["checkpoint_sha256"],
    }


def load_inputs(cfg: dict, split: str) -> dict:
    """Saved maps, their integrity record and the metadata rows, in npz order. Asserts the rows belong to the split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    npz_path, json_path = map_files(cfg, split)
    with np.load(npz_path) as z:
        npz = {k: z[k] for k in z.files}
    integrity = json.loads(json_path.read_text())
    check = check_integrity(npz, integrity, int(cfg["gradcam"]["expected_n"][split]))
    names = [str(n) for n in npz["basenames"]]
    meta = (
        pd.read_parquet(
            repo_path(cfg["paths"]["metadata_parquet"]),
            columns=[
                "basename",
                "role",
                "fold",
                "class_code",
                "plane_code",
                "split_group",
                "mask_path",
                "processed_z_path",
            ],
        )
        .set_index("basename")
        .loc[names]
        .reset_index()
    )
    if split == "val":
        if not ((meta["role"] == "dev").all() and (meta["fold"] == int(cfg["fold"])).all()):
            raise PermissionError("val maps contain images outside the dev validation fold")
    elif not (meta["role"] == "internal_test").all():
        raise RuntimeError("internal-test maps contain images outside the internal test")
    if (meta["class_code"].to_numpy().astype(str) != npz["class_true"].astype(str)).any():
        raise RuntimeError("npz class_true differs from metadata")
    if meta["split_group"].isna().any():
        raise RuntimeError("missing split_group")
    check["npz"] = str(npz_path.relative_to(repo_path(".").resolve()))
    check["npz_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    return {"npz": npz, "meta": meta, "check": check, "integrity": integrity}


def read_grey(path: str) -> np.ndarray:
    img = cv2.imread(str(repo_path(path)), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != (SIZE, SIZE):
        raise ValueError(f"{path}: shape {img.shape}, expected ({SIZE}, {SIZE})")
    return img


def tertile_cutpoints_px(cfg: dict) -> list[float]:
    """The P4 cut-points (fold-0 TRAIN mask areas), checked against the file P4 training wrote."""
    expected = [float(v) for v in cfg["evaluation"]["size_tertile_cutpoints_px"]]
    saved = json.loads((MODELS / cfg["evaluation"]["segmenter_run_id"] / "seg_meta.json").read_text())[
        "size_tertile_cutpoints_px"
    ]
    if [float(v) for v in saved] != expected:
        raise RuntimeError(f"tertile cut-points {saved} differ from the config {expected}")
    return expected


def unstable_label(cfg: dict) -> str:
    """The layer3 warning, with the value read from the validation pre-flight JSON."""
    pre = json.loads((METRICS / f"{cfg['gradcam']['run_id']}.json").read_text())["metrics"]
    return UNSTABLE_LABEL.format(pre["equivalence"]["layers"]["layer3"]["median_spearman"])


# ------------------------------------------------------------------ build
def evaluate(cfg: dict, split: str, inputs: dict) -> dict:
    """All metrics of one split from already loaded inputs; ``headline`` is the first key of the result."""
    ev = cfg["evaluation"]
    tol, sigmas = float(ev["tolerance_px"]), [float(s) for s in ev["gaussian_sigma_r"]]
    n_boot, seed = int(cfg["bootstrap"]["n_resamples"]), int(cfg["bootstrap"]["seed"])
    npz, meta = inputs["npz"], inputs["meta"]
    tumor = np.flatnonzero(meta["class_code"].to_numpy() != "no")
    if len(tumor) != int(ev["expected_n_tumor"][split]):
        raise RuntimeError(
            f"{split}: {len(tumor)} tumor images, expected {ev['expected_n_tumor'][split]}: stop and ask"
        )
    cut = tertile_cutpoints_px(cfg)

    masks, distances, baselines, info, centre_outside = [], [], [], [], 0
    for i in tumor:
        row = meta.iloc[i]
        gt = read_grey(row["mask_path"]) > MASK_THRESHOLD
        head = head_geometry(read_grey(row["processed_z_path"]))
        distance = mask_distance(gt)
        masks.append(gt)
        distances.append(distance)
        baselines.append(baseline_scores(gt, distance, head, sigmas, tol))
        centre_outside += int(not head["brain"][head["centre_xy"][1], head["centre_xy"][0]])
        info.append(
            {
                "image_id": row["basename"],
                "class_true": row["class_code"],
                "plane_code": row["plane_code"],
                "split_group": row["split_group"],
                "gt_area": int(gt.sum()),
                "target": str(npz["class_target"][i]),
                "size_tertile": size_tertile(int(gt.sum()), cut),
            }
        )
    info = pd.DataFrame(info)
    info["correct"] = info["target"] == info["class_true"]

    rows = {}
    for name, field in ROWS.items():
        cam = score_table(npz[field][tumor], masks, distances, tol)
        table = pd.concat([info, cam[["all_zero", "tied_max"]], paired_columns(cam, baselines)], axis=1)
        layer, precision = name.split("_")
        rows[name] = {
            "role": "primary" if name == PRIMARY else "secondary",
            "layer": layer,
            "precision": precision,
            "npz_field": field,
            **({"label": unstable_label(cfg)} if layer == "layer3" else {}),
            **summarize(table, n_boot, seed),
        }

    wrong = info[~info["correct"]]
    return {
        "headline": headline(rows[PRIMARY], sigmas[0]),
        "flags": {"cam_vs_uniform_energy": uniform_flag(rows[PRIMARY])},
        "note": "dev rehearsal; nothing chosen from it"
        if split == "val"
        else "internal-test: maps from the one --final run; no model run here, nothing tuned or chosen",
        "set": split,
        "primary_row": PRIMARY,
        "precision_decision": cfg["gradcam"]["precision_decision"],
        "population": {
            "n_tumor": int(len(info)),
            "n_correct": int(info["correct"].sum()),
            "n_misclassified": int(len(wrong)),
            "n_misclassified_called_no_tumor": int((wrong["target"] == "no").sum()),
            "correct_means": "A15 decision (the explained class) equals the true class",
            "n_brain_centroid_outside_brain": int(centre_outside),
        },
        "definitions": {
            "up_map": "scale_cam_image(scale_cam_image(np.maximum(low, 0), (256, 256))); first maximum in row-major order",
            "pointing_strict": f"mask (> {MASK_THRESHOLD}) contains the maximum",
            "pointing_15px": f"Euclidean distance from the maximum to the nearest mask pixel <= {tol:g}",
            "energy": "sum(up x mask) / sum(up), whole image",
            "all_zero_map": "miss, energy 0",
            "brain": "btmri.location.brain.brain_mask_from_processed; r_eq = sqrt(area / pi); centroid rounded to the nearest pixel",
            CENTRE: "the brain centroid pixel (pointing only: a point has no energy)",
            "gaussian": f"exp(-d^2 / 2 sigma^2) x brain, sigma = {sigmas[0]} r_eq primary, {sigmas[1:]} sensitivity; its pointing "
            "values equal the centre point's (same peak)",
            UNIFORM: "energy and strict pointing = |mask and brain| / |brain|; 15 px pointing = |dilate15(mask) and brain| / |brain|",
            "paired_difference": "mean over images of CAM - baseline",
            "size_tertiles": {
                "cutpoints_px": cut,
                "rule": "small: area <= c1; medium: c1 < area <= c2; large: area > c2",
            },
        },
        "bootstrap": {"n_resamples": n_boot, "seed": seed, "level": 0.95, "cluster_col": "split_group"},
        "input_check": inputs["check"],
        "sanity_check_adebayo": "deferred to P8",
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/xai.yaml")
    ap.add_argument("--split", required=True, choices=SPLITS)
    args = ap.parse_args(argv)
    cfg = load_config(repo_path(args.config))
    ev, split = cfg["evaluation"], args.split
    with no_model():
        inputs = load_inputs(cfg, split)
        metrics = evaluate(cfg, split, inputs)
    out = METRICS / ("p5_gradcam_eval_val.json" if split == "val" else "p5_gradcam_eval.json")
    write_metrics_json(
        out,
        run_id=ev["val_run_id" if split == "val" else "internal_test_run_id"],
        phase=5,
        task="XAI",
        cfg=cfg,
        metrics=metrics,
        artifacts=[f"reports/metrics/{out.name}", metrics["input_check"]["npz"]],
        split="dev fold-0 validation" if split == "val" else gate.SPLIT_LABELS[split],
    )
    print(metrics["population"])
    for name, group in metrics["headline"]["groups"].items():
        if not group["n"]:
            print(f"{name}: n=0")
            continue
        cells = [f"CAM {group['cam'][m]['point']:.3f}" for m in METRIC_KEYS]
        print(f"{name} n={group['n']} | " + " | ".join(f"{m} {c}" for m, c in zip(METRIC_KEYS, cells)))
    print(metrics["flags"]["cam_vs_uniform_energy"])


if __name__ == "__main__":
    main()
