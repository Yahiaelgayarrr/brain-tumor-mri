"""P4.3 step 3: choose the minimum component area of the selected U-Net on fold-0 validation only (D-013, D-012).

``python -m btmri.eval.seg_postprocess``

Small isolated blobs in a predicted mask are usually noise; dropping components below ``min_area`` pixels removes them. Rule,
fixed before the sweep (G5): over min_area = 0..50 px (8-connectivity, keep components >= min_area, threshold 0.5), take the
value with the highest val mean Dice over tumor images; values equal at the 4th decimal tie and the LARGER area wins. The D-013
side condition "do not raise the no-tumor false-positive rate" cannot bind, because a larger min_area only removes components;
this is checked, not assumed.

CPU only, from the saved val masks and the processed ground-truth masks; no model is run, no test image is read.
Writes ``reports/metrics/p4_postprocess.json``, ``models/<run>/postprocess.json`` (read by later evaluations) and
``reports/figures/p4_postprocess_sweep.png``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

from btmri.data.datasets import MASK_THRESHOLD, load_folds
from btmri.eval import seg_metrics
from btmri.eval.seg_predict import THRESHOLD, load_masks
from btmri.eval.seg_runner import POSTPROCESS
from btmri.utils.config import load_seg_config
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import METRICS, MODELS, REPORTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUN = "P4-SEG-005"
MIN_AREAS = tuple(range(0, 51))
TIE_DECIMALS = 4
OUT = "p4_postprocess.json"
FIGURE = "p4_postprocess_sweep.png"
RULE_TEXT = (
    "choose the min_area in 0..50 px that maximizes val mean Dice over tumor images; values equal at the 4th decimal tie and "
    "the larger min_area wins; the no-tumor FP rate must not rise (non-increasing in min_area by construction, verified)"
)


def choose_min_area(sweep: list[dict]) -> int:
    """The pre-registered rule on a sweep of {min_area, mean_dice}: highest rounded mean Dice, ties -> larger min_area."""
    if not sweep or any(not math.isfinite(r["mean_dice"]) for r in sweep):
        raise ValueError("the rule needs a non-empty sweep with finite mean Dice")
    best = max(round(r["mean_dice"], TIE_DECIMALS) for r in sweep)
    return max(int(r["min_area"]) for r in sweep if round(r["mean_dice"], TIE_DECIMALS) == best)


def fp_is_non_increasing(sweep: list[dict]) -> bool:
    """True if the false-positive count never goes up as min_area grows."""
    counts = [r["n_fp"] for r in sorted(sweep, key=lambda r: r["min_area"])]
    return all(b <= a for a, b in zip(counts, counts[1:]))


def sweep_masks(
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    is_tumor: np.ndarray,
    brain_area_px: np.ndarray,
    min_areas: tuple[int, ...] = MIN_AREAS,
) -> list[dict]:
    """One row per min_area, computed with the same filter and per-image record as ``btmri.eval``."""
    raw_nonempty = np.array([bool(p.any()) for p in preds])
    out = []
    for area in min_areas:
        rec = pd.DataFrame(
            [
                seg_metrics.per_image_record(p, g, bool(t), b, area)
                for p, g, t, b in zip(preds, gts, is_tumor, brain_area_px)
            ]
        )
        rec["is_tumor"] = is_tumor
        tumor, healthy = seg_metrics.tumor_summary(rec), seg_metrics.no_tumor_summary(rec)
        empty = (rec["pred_area"] == 0).to_numpy()
        out.append(
            {
                "min_area": int(area),
                "mean_dice": tumor["dice"]["mean"],
                "median_dice": tumor["dice"]["median"],
                "mean_iou": tumor["iou"]["mean"],
                "n_tumor": tumor["n"],
                "n_tumor_empty": int((is_tumor & empty).sum()),
                "n_tumor_made_empty": int((is_tumor & empty & raw_nonempty).sum()),
                "n_fp": healthy["n_fp"],
                "n_no_tumor": healthy["n"],
                "fp_rate": healthy["fp_rate"],
                "mean_false_area_px_all": healthy["mean_false_area_px_all"],
                "mean_false_area_pct_brain_all": healthy["mean_false_area_pct_brain_all"],
                "mean_false_area_px_fp_only": healthy["mean_false_area_px_fp_only"],
            }
        )
    return out


def load_val(
    run_id: str, cfg: dict, predictions_dir: Path = REPORTS / "predictions"
) -> tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]:
    """(saved val table, predicted masks, ground-truth masks); refuses anything that is not a fold-0 dev image."""
    df = pd.read_parquet(predictions_dir / f"{run_id}_val_seg.parquet")
    folds = load_folds()
    val_names = set(folds.loc[folds["fold"] == 0, "basename"])
    if set(df["image_id"]) != val_names:
        raise PermissionError("the saved predictions are not exactly the fold-0 validation images")
    masks = load_masks(predictions_dir / f"{run_id}_val_seg_masks.npz")
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "mask_path"])
    paths = meta[meta["basename"].isin(val_names)].set_index("basename")["mask_path"]
    preds, gts = [], []
    for name, tumor in zip(df["image_id"], df["is_tumor"]):
        preds.append(masks[name])
        if tumor:
            m = cv2.imread(str(repo_path(paths[name])), cv2.IMREAD_GRAYSCALE)
            gts.append(m > MASK_THRESHOLD)
        else:
            gts.append(np.zeros(masks[name].shape, bool))
    return df, preds, gts


def made_empty_details(df: pd.DataFrame, preds: list[np.ndarray], gts: list[np.ndarray], min_area: int) -> list[dict]:
    """The tumor images whose whole prediction the filter deletes at ``min_area``: what the rule costs, image by image."""
    out = []
    for row, p, g in zip(df.itertuples(), preds, gts):
        if row.is_tumor and p.any() and not seg_metrics.remove_small_components(p, min_area).any():
            out.append(
                {
                    "image_id": row.image_id,
                    "class_code": row.class_code,
                    "gt_area_px": int(g.sum()),
                    "raw_pred_area_px": int(p.sum()),
                    "raw_dice": seg_metrics.dice(p, g),
                }
            )
    return out


def check_matches_saved(df: pd.DataFrame, preds: list[np.ndarray], gts: list[np.ndarray]) -> None:
    """At min_area 0 the recomputation must give the saved per-image numbers, or the inputs do not belong together."""
    for row, p, g in zip(df.itertuples(), preds, gts):
        r = seg_metrics.per_image_record(p, g, bool(row.is_tumor), row.brain_area_px, 0)
        same_dice = (math.isnan(r["dice"]) and math.isnan(row.dice)) or abs(r["dice"] - row.dice) < 1e-12
        if r["gt_area"] != row.gt_area or r["pred_area"] != row.pred_area or not same_dice:
            raise RuntimeError(f"{row.image_id}: recomputed record differs from the saved one")


def plot_sweep(sweep: list[dict], chosen: int, run_id: str, path) -> None:
    x = [r["min_area"] for r in sweep]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    panels = (
        (axes[0], "mean_dice", "val mean Dice, tumor images (0–1)", "#0072B2", f"Dice (n={sweep[0]['n_tumor']} tumor)"),
        (
            axes[1],
            "fp_rate",
            "val no-tumor FP rate (share of images)",
            "#D55E00",
            f"FP rate (n={sweep[0]['n_no_tumor']} no-tumor)",
        ),
    )
    for ax, key, ylabel, color, label in panels:
        y = [r[key] for r in sweep]
        ax.plot(x, y, color=color, lw=2, label=label)
        ax.plot([chosen], [y[x.index(chosen)]], "o", ms=9, color="black", label=f"chosen min_area = {chosen} px")
        ax.axvline(chosen, color="black", lw=1, ls="--")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=9)
    axes[1].set_xlabel("minimum component area (px at 256×256)")
    axes[1].set_ylim(bottom=0)
    axes[0].ticklabel_format(axis="y", useOffset=False)
    fig.suptitle(f"{run_id}: small-component removal, fold-0 validation (note the narrow Dice axis)")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    cfg = load_seg_config("configs/seg_base.yaml")
    df, preds, gts = load_val(RUN, cfg)
    check_matches_saved(df, preds, gts)
    sweep = sweep_masks(preds, gts, df["is_tumor"].to_numpy(bool), df["brain_area_px"].to_numpy(float))
    if not fp_is_non_increasing(sweep):
        raise RuntimeError("the FP count rose with min_area: the filter is wrong")
    chosen = choose_min_area(sweep)
    at = {r["min_area"]: r for r in sweep}
    best = round(at[chosen]["mean_dice"], TIE_DECIMALS)
    metrics = {
        "model_run_id": RUN,
        "split": "dev fold 0 validation",
        "sigmoid_threshold": THRESHOLD,
        "connectivity": seg_metrics.CONNECTIVITY,
        "rule": RULE_TEXT,
        "chosen_min_area": chosen,
        "tied_min_areas_at_4dp": [r["min_area"] for r in sweep if round(r["mean_dice"], TIE_DECIMALS) == best],
        "chosen_at_range_edge": chosen in (MIN_AREAS[0], MIN_AREAS[-1]),
        "fp_non_increasing_verified": True,
        "at_min_area_0": at[0],
        "at_chosen": at[chosen],
        "delta_mean_dice_chosen_minus_0": at[chosen]["mean_dice"] - at[0]["mean_dice"],
        "delta_n_fp_chosen_minus_0": at[chosen]["n_fp"] - at[0]["n_fp"],
        "dice_range_over_sweep": max(r["mean_dice"] for r in sweep) - min(r["mean_dice"] for r in sweep),
        "tumor_images_made_empty_at_chosen": made_empty_details(df, preds, gts, chosen),
        "min_val_tumor_gt_area_px": int(min(g.sum() for g, t in zip(gts, df["is_tumor"]) if t)),
        "n_val_tumor_gt_area_below_chosen": int(sum(g.sum() < chosen for g, t in zip(gts, df["is_tumor"]) if t)),
        "note": "min_area is fitted on these val images, so the val Dice at the chosen value is slightly optimistic",
        "sweep": sweep,
    }
    source = f"reports/metrics/{OUT}"
    write_metrics_json(
        METRICS / OUT,
        run_id="P4-REP-005",
        phase=4,
        task="REP",
        cfg=cfg,
        metrics=metrics,
        split="dev fold 0 validation",
        artifacts=[
            source,
            f"reports/figures/{FIGURE}",
            f"reports/predictions/{RUN}_val_seg.parquet",
            f"reports/predictions/{RUN}_val_seg_masks.npz",
            f"models/{RUN}/{POSTPROCESS}",
        ],
    )
    (MODELS / RUN / POSTPROCESS).write_text(
        json.dumps({"min_area": chosen, "threshold": THRESHOLD, "rule": RULE_TEXT, "source": source}, indent=2) + "\n"
    )
    plot_sweep(sweep, chosen, RUN, REPORTS / "figures" / FIGURE)
    print(
        f"chosen min_area {chosen} px | Dice {at[0]['mean_dice']:.6f} -> {at[chosen]['mean_dice']:.6f} | "
        f"FP {at[0]['n_fp']}/{at[0]['n_no_tumor']} -> {at[chosen]['n_fp']}/{at[chosen]['n_no_tumor']} | "
        f"tumor images made empty {at[chosen]['n_tumor_made_empty']} | ties {metrics['tied_min_areas_at_4dp']}"
    )
    for r in sweep:
        print(
            f"  {r['min_area']:2d} dice {r['mean_dice']:.6f} FP {r['n_fp']:3d} made-empty {r['n_tumor_made_empty']} "
            f"false px {r['mean_false_area_px_all']:.3f}"
        )


if __name__ == "__main__":
    main()
