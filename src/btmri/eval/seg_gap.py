"""P4.3 step 1: train-set inference without augmentation, for the train–val gap of the segmenter (rubric step 7).

``python -m btmri.eval.seg_gap``

The training-time "train Dice" is measured on augmented batches while the weights are still changing, so it is not comparable
with val Dice. Here each best checkpoint is run once, in eval mode, on its fold-0 TRAIN images exactly as val images are read
(normalise only), threshold 0.5, min_area 0. Gap = train − val: a large positive gap means the network fits the images it was
trained on much better than unseen ones (overfitting).

Only dev rows are read (L1); no test set, no ``--final``. Writes ``reports/metrics/p4_train_val_gap.json``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
import yaml

from btmri.data.datasets import SegmentationDataset, fold_split
from btmri.data.transforms import build_transform
from btmri.eval import seg_metrics
from btmri.eval.seg_predict import THRESHOLD, predict_masks
from btmri.eval.seg_runner import _loader
from btmri.models.seg import build_unet
from btmri.train.engine import amp_dtype
from btmri.train.segment import assert_dev_only
from btmri.utils.config import load_seg_config
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import METRICS, MODELS, REPORTS
from btmri.utils.seed import set_seed

RUNS = ("P4-SEG-003", "P4-SEG-004", "P4-SEG-005")
FOLD = 0
N_TRAIN_TUMOR, N_TRAIN_NO_TUMOR = 2494, 642
REPRODUCE_TOL = 1e-4  # this code path must give the saved val mean Dice again
OUT = "p4_train_val_gap.json"


def score(preds: np.ndarray, gts: np.ndarray, is_tumor: np.ndarray, classes: np.ndarray) -> dict:
    """Mean Dice / IoU over tumor images (empty prediction = 0) and the false-positive count over no-tumor images, min_area 0."""
    tumor, healthy = np.flatnonzero(is_tumor), np.flatnonzero(~is_tumor)
    d = np.array([seg_metrics.dice(preds[i], gts[i]) for i in tumor])
    j = np.array([seg_metrics.iou(preds[i], gts[i]) for i in tumor])
    n_fp = int(sum(bool(preds[i].any()) for i in healthy))
    return {
        "n_tumor": int(len(tumor)),
        "mean_dice": float(d.mean()),
        "median_dice": float(np.median(d)),
        "mean_iou": float(j.mean()),
        "mean_dice_per_class": {str(c): float(d[classes[tumor] == c].mean()) for c in sorted(set(classes[tumor]))},
        "n_no_tumor": int(len(healthy)),
        "n_fp": n_fp,
        "fp_rate": n_fp / len(healthy) if len(healthy) else float("nan"),
    }


def gap(train: dict, val: dict) -> dict:
    """train − val for the numbers that have both sides."""
    return {
        "gap_mean_dice": train["mean_dice"] - val["mean_dice"],
        "gap_mean_iou": train["mean_iou"] - val["mean_iou"],
        "gap_fp_rate": train["fp_rate"] - val["fp_rate"],
        "gap_mean_dice_per_class": {
            c: train["mean_dice_per_class"][c] - val["mean_dice_per_class"][c] for c in val["mean_dice_per_class"]
        },
    }


def _predict(model, rows: pd.DataFrame, cfg: dict, device, dtype) -> dict:
    ds = SegmentationDataset(
        rows, cfg, build_transform(cfg, train=False), include_empty=True
    )  # final=False: dev rows only
    assert_dev_only(ds.basenames, cfg)
    preds, gts, names, _, _ = predict_masks(model, _loader(ds, cfg), device, dtype)
    assert names == ds.basenames, "prediction order changed"
    classes = ds.rows["class_code"].to_numpy()
    return score(preds, gts, classes != "no", classes)


def run_one(run_id: str, device, dtype) -> dict:
    cfg = yaml.safe_load((MODELS / run_id / "config.yaml").read_text())
    if cfg["task"] != "seg" or int(cfg["fold"]) != FOLD:
        raise RuntimeError(f"{run_id} is not a fold-{FOLD} segmentation run")
    set_seed(int(cfg["seed"]))
    if not cfg["train"]["deterministic"]:
        torch.use_deterministic_algorithms(False)
    model = build_unet(cfg["model"], pretrained=False)
    ckpt = torch.load(MODELS / run_id / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    train_rows, val_rows = fold_split(FOLD)
    train = _predict(model, train_rows, cfg, device, dtype)
    if (train["n_tumor"], train["n_no_tumor"]) != (N_TRAIN_TUMOR, N_TRAIN_NO_TUMOR):
        raise RuntimeError(f"{run_id}: fold-{FOLD} train has {train['n_tumor']} / {train['n_no_tumor']} images")
    val = _predict(model, val_rows, cfg, device, dtype)

    history = json.loads((METRICS / f"{run_id}.json").read_text())["metrics"]
    saved = json.loads((METRICS / f"{run_id}_val_seg.json").read_text())["metrics"]["raw"]
    diff = abs(val["mean_dice"] - saved["tumor"]["overall"]["dice"]["mean"])
    if diff > REPRODUCE_TOL or val["n_fp"] != saved["no_tumor"]["overall"]["n_fp"]:
        raise RuntimeError(
            f"{run_id}: val re-prediction differs from the saved evaluation (|d Dice| {diff}, FP {val['n_fp']})"
        )
    seen = bool(cfg["train"]["include_empty"])
    best = history["history"][history["best_epoch"] - 1]
    return {
        "loss": cfg["loss"]["name"],
        "include_empty": seen,
        "best_epoch": history["best_epoch"],
        "checkpoint_epoch": int(ckpt["epoch"]),
        "train": train,
        "val": val,
        **gap(train, val),
        "train_no_tumor_images_seen_in_training": seen,
        "train_fp_label": "no-tumor images the model was trained on"
        if seen
        else "unseen: fold-0 train no-tumor images, not used to train this tumor-only model",
        "train_dice_augmented_at_best_epoch": best["train_dice"],
        "val_reproduces_saved_abs_diff_dice": diff,
    }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = amp_dtype()
    runs = {}
    for r in RUNS:
        runs[r] = run_one(r, device, dtype)
        m = runs[r]
        print(
            f"{r}: train Dice {m['train']['mean_dice']:.4f} | val {m['val']['mean_dice']:.4f} | gap {m['gap_mean_dice']:+.4f} | "
            f"FP train {m['train']['n_fp']}/{m['train']['n_no_tumor']} val {m['val']['n_fp']}/{m['val']['n_no_tumor']}",
            flush=True,
        )
    metrics = {
        "definition": "best checkpoint, eval mode, no augmentation, threshold 0.5, min_area 0; mean per-image Dice over tumor "
        "images (empty prediction = 0); FP = any predicted pixel on a no-tumor image; gap = train − val",
        "sigmoid_threshold": THRESHOLD,
        "min_area": 0,
        "augmentation": "none (normalise only)",
        "fold": FOLD,
        "runs": runs,
    }
    write_metrics_json(
        METRICS / OUT,
        run_id="P4-REP-004",
        phase=4,
        task="REP",
        cfg=load_seg_config("configs/seg_base.yaml"),
        metrics=metrics,
        split="dev fold 0 train and validation",
        artifacts=[
            f"reports/metrics/{OUT}",
            *[f"reports/metrics/{r}_val_seg.json" for r in RUNS],
            str(REPORTS.name) + "/figures/p4_train_val_gap.png",
        ],
    )
    print("->", METRICS / OUT)


if __name__ == "__main__":
    main()
