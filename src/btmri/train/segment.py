"""Train the U-Net tumor segmenter on one dev fold (D-013, D-010, D-012).

``python -m btmri.train.segment --config configs/seg_base.yaml --fold 0 [--run-id P4-SEG-00N] [--override key=value ...]``

Train rows = fold-train tumor images (plus no-tumor images with empty masks if ``train.include_empty``). Validation rows = ALL
fold-val images, identical for every arm: tumor images give Dice, no-tumor images give the false-positive rate. Only dev rows are
read (L1). The best epoch is the one with the highest val mean Dice over tumor images.

Outputs: models/<run_id>/{best.pt, config.yaml, seg_meta.json, metrics.json}, reports/metrics/<run_id>.json, logs/<run_id>.log
and, through ``btmri.eval.seg_runner``, the val predictions of the best checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from btmri.data.datasets import MASK_THRESHOLD, SegmentationDataset, fold_split
from btmri.data.transforms import build_transform
from btmri.eval import gate, seg_metrics
from btmri.eval.seg_predict import binarize_logits, predict_masks
from btmri.eval.seg_runner import SEG_META, SegEvalEnv, run_seg_eval
from btmri.models import count_parameters
from btmri.models.seg import build_unet
from btmri.train.engine import EarlyStopper, amp_dtype, autocast, lr_factor
from btmri.train.runs import phase_of, reserve_run_id
from btmri.train.seg_loss import SegLoss
from btmri.utils.config import load_seg_config, seg_out_of_range
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import DOCS, LOGS, METRICS, MODELS, REPORTS
from btmri.utils.seed import make_loader, set_seed

PHASE = 4
ETA_AFTER_STEPS = 20
STEADY_AFTER_STEPS = 20  # first steps include loader start-up and cuDNN set-up: excluded from the steady step time
TYPICAL_STOP_EPOCHS = 30  # planning figure for the projection only


@dataclass
class SegTrainDirs:
    models: Path = MODELS
    metrics: Path = METRICS
    predictions: Path = REPORTS / "predictions"
    logs: Path = LOGS
    experiments_md: Path = DOCS / "03_EXPERIMENTS.md"


# ------------------------------------------------------------------ data
def assert_dev_only(basenames: list[str], cfg: dict) -> None:
    """L1 belt-and-braces on top of the dataset guard: every row a loader will read has role ``dev`` and is not excluded."""
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "role"]).set_index(
        "basename"
    )
    roles = meta.loc[basenames, "role"]
    if not (roles == "dev").all():
        raise PermissionError(
            f"non-dev rows in a training-time loader: {roles[roles != 'dev'].value_counts().to_dict()}"
        )
    excluded = set(pd.read_csv(repo_path(f"{cfg['paths']['processed_dir']}/exclusions.csv"))["basename"])
    if excluded & set(basenames):
        raise PermissionError("excluded images in a training-time loader")


@dataclass
class SegData:
    train_ds: SegmentationDataset
    val_ds: SegmentationDataset
    train_loader: torch.utils.data.DataLoader
    val_loader: torch.utils.data.DataLoader
    info: dict


def _counts(ds: SegmentationDataset) -> dict:
    tumor = ds.rows["class_code"].ne("no")
    return {
        "n": int(len(ds)),
        "tumor": int(tumor.sum()),
        "no_tumor": int((~tumor).sum()),
        "per_class": {str(c): int(n) for c, n in ds.rows["class_code"].value_counts().sort_index().items()},
    }


def build_seg_data(cfg: dict, fold: int) -> SegData:
    """Datasets and loaders of one fold; counts are checked against folds.csv."""
    tc, seed, bs, nw = cfg["train"], int(cfg["seed"]), int(cfg["train"]["batch_size"]), int(cfg["train"]["num_workers"])
    train_rows, val_rows = fold_split(fold)
    tf = build_transform(cfg, train=True)
    tf.set_random_seed(seed)  # workers are reseeded by seed_worker; this covers num_workers = 0
    include_empty = bool(tc["include_empty"])
    train_ds = SegmentationDataset(train_rows, cfg, tf, include_empty=include_empty)
    val_ds = SegmentationDataset(val_rows, cfg, build_transform(cfg, train=False), include_empty=True)
    assert_dev_only(train_ds.basenames + val_ds.basenames, cfg)
    train_loader = make_loader(train_ds, bs, shuffle=True, seed=seed, num_workers=nw, drop_last=True)
    val_loader = make_loader(val_ds, bs, shuffle=False, seed=seed, num_workers=nw)

    expect_train = int((train_rows["class_code"] != "no").sum()) + (
        int((train_rows["class_code"] == "no").sum()) if include_empty else 0
    )
    assert len(train_ds) == expect_train and len(val_ds) == len(val_rows), "dataset sizes disagree with folds.csv"
    info = {
        "fold": int(fold),
        "include_empty": include_empty,
        "train": _counts(train_ds),
        "val": _counts(val_ds),
        "folds_csv": {
            "train": {
                "tumor": int((train_rows["class_code"] != "no").sum()),
                "no_tumor": int((train_rows["class_code"] == "no").sum()),
            },
            "val": {
                "tumor": int((val_rows["class_code"] != "no").sum()),
                "no_tumor": int((val_rows["class_code"] == "no").sum()),
            },
        },
        "steps_per_epoch": len(train_loader),
        "all_rows_role_dev": True,
    }
    return SegData(train_ds, val_ds, train_loader, val_loader, info)


def train_tumor_areas(train_rows: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Mask areas (px at 256x256) of the fold-train tumor images, for the size tertiles (G8)."""
    names = train_rows.loc[train_rows["class_code"] != "no", "basename"].tolist()
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "mask_path"]).set_index(
        "basename"
    )
    return np.array(
        [
            int((cv2.imread(str(repo_path(p)), cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD).sum())
            for p in meta.loc[names, "mask_path"]
        ]
    )


def size_tertile_meta(cfg: dict, fold: int) -> dict:
    areas = train_tumor_areas(fold_split(fold)[0], cfg)
    return {
        "size_tertile_cutpoints_px": seg_metrics.tertile_cutpoints(areas),
        "n_train_tumor_masks": int(len(areas)),
        "source": f"fold-{fold} TRAIN tumor mask areas (processed 256x256 masks > {MASK_THRESHOLD})",
        "rule": "small: area <= c1; medium: c1 < area <= c2; large: area > c2",
    }


# ------------------------------------------------------------------ one step / one epoch
def batch_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Hard per-image Dice (threshold 0.5) of the tumor-bearing images of a batch; images with an empty target are left out."""
    p = binarize_logits(logits).flatten(1)
    g = (target > 0.5).flatten(1)
    keep = g.any(1)
    inter = (p & g).sum(1)[keep].float()
    return 2 * inter / (p.sum(1)[keep] + g.sum(1)[keep]).float()


def train_step(
    model: nn.Module, x, y, criterion, optimizer, scaler, device, dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with autocast(device, dtype):
        logits = model(x)
    loss = criterion(logits.float(), y)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite training loss")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.detach(), batch_dice(logits.detach(), y)


def validate_epoch(model: nn.Module, data: SegData, criterion, device, dtype) -> dict:
    """Val loss, mean Dice / IoU over tumor images and FP rate over no-tumor images (min_area 0), same definitions as eval."""
    preds, gts, names, loss, _ = predict_masks(model, data.val_loader, device, dtype, criterion)
    assert names == data.val_ds.basenames, "validation order changed"
    tumor = data.val_ds.rows["class_code"].ne("no").to_numpy()
    dices = [seg_metrics.dice(preds[i], gts[i]) for i in np.flatnonzero(tumor)]
    ious = [seg_metrics.iou(preds[i], gts[i]) for i in np.flatnonzero(tumor)]
    fp = [bool(preds[i].any()) for i in np.flatnonzero(~tumor)]
    return {
        "val_loss": loss,
        "val_dice": float(np.mean(dices)),
        "val_iou": float(np.mean(ious)),
        "val_fp_rate": float(np.mean(fp)),
    }


# ------------------------------------------------------------------ run
def _claim_run_id(run_id: str | None, dirs: SegTrainDirs, overwrite: bool) -> str:
    """Auto-number, or use the given ID if it has no outputs yet (``overwrite`` re-runs its own, never a test-evaluated one)."""
    if run_id is None:
        return reserve_run_id("SEG", dirs.models, [dirs.metrics, dirs.predictions], dirs.experiments_md, phase=PHASE)
    if not re.fullmatch(rf"P(?:{PHASE}|7)-SEG-\d{{3}}", run_id):
        raise ValueError(f"run id {run_id!r} is not P{PHASE}-SEG-NNN")
    if dirs.experiments_md.is_file() and any(r == run_id for r, _ in gate.logged_pairs(dirs.experiments_md)):
        raise PermissionError(f"{run_id} has a test-set evaluation in the log; it must not be retrained (L5)")
    used = [p for d in (dirs.metrics, dirs.predictions) if d.exists() for p in d.glob(f"{run_id}*")]
    model_dir = dirs.models / run_id
    used += list(model_dir.glob("*")) if model_dir.exists() else []
    if used and not overwrite:
        raise FileExistsError(
            f"{run_id} already has outputs (e.g. {used[0]}); use a new ID, or --overwrite to redo this run"
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    return run_id


def train_seg(
    cfg: dict, fold: int, run_id: str | None = None, dirs: SegTrainDirs | None = None, overwrite: bool = False
) -> str:
    """Train, keep the best-val checkpoint, evaluate it on val, write all outputs; returns the run ID."""
    dirs = dirs or SegTrainDirs()
    tc, seed = cfg["train"], int(cfg["seed"])
    set_seed(seed)
    if not tc["deterministic"]:
        torch.use_deterministic_algorithms(False)
    data = build_seg_data(cfg, fold)
    run_id = _claim_run_id(run_id, dirs, overwrite)
    model_dir = dirs.models / run_id
    dirs.logs.mkdir(parents=True, exist_ok=True)
    log_file = (dirs.logs / f"{run_id}.log").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    cfg = {**cfg, "run_id": run_id, "fold": int(fold)}
    (model_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    tertiles = size_tertile_meta(cfg, fold)
    (model_dir / SEG_META).write_text(json.dumps(tertiles, indent=2) + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = amp_dtype()
    model = build_unet(cfg["model"]).to(device)
    n_params = count_parameters(model)
    criterion = SegLoss(cfg["loss"]["name"], cfg["loss"]["bce_weight"])
    bad = seg_out_of_range(cfg)
    log(
        f"[{run_id}] {cfg.get('label') or ''} U-Net/{cfg['model']['encoder']} params={n_params['total']:,} fold={fold} device={device} amp={dtype}"
    )
    log(f"[{run_id}] train {data.info['train']} | val {data.info['val']}")
    log(f"[{run_id}] loss = {criterion.formula}")
    if bad:
        log(f"[{run_id}] WARNING: recipe outside the pre-registered ranges: {bad}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps, epochs = len(data.train_loader), int(tc["max_epochs"])
    total_steps, warmup = steps * epochs, steps * int(tc["warmup_epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16 and device.type == "cuda")
    stopper = EarlyStopper(int(tc["patience"]))
    best_path = model_dir / "best.pt"
    history: list[dict] = []
    first_losses: list[float] = []
    early_stop_epoch = None
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        t0 = time.time()
        total_loss, n_seen, step_losses, dices, t_steady = 0.0, 0, [], [], None
        lr = optimizer.param_groups[0]["lr"]
        for step, (x, y, _) in enumerate(data.train_loader):
            lr = optimizer.param_groups[0]["lr"]
            loss, d = train_step(model, x, y, criterion, optimizer, scaler, device, dtype)
            scheduler.step()
            step_losses.append(float(loss))
            total_loss += step_losses[-1] * len(x)
            n_seen += len(x)
            dices.append(d.cpu())
            if step + 1 == STEADY_AFTER_STEPS:
                t_steady = time.time()
            if epoch == 1 and step + 1 == min(ETA_AFTER_STEPS, steps):
                per_epoch = (time.time() - t0) / (step + 1) * steps
                log(
                    f"[{run_id}] ETA: ~{per_epoch:.0f} s of training per epoch, ≤ {per_epoch * epochs / 60:.1f} min for {epochs} epochs "
                    "(includes loader start-up; validation adds to it, early stopping can end sooner)"
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_s = time.time() - t0
        steady = (
            (time.time() - t_steady) / (steps - STEADY_AFTER_STEPS) if t_steady and steps > STEADY_AFTER_STEPS else None
        )
        t_val = time.time()
        val = validate_epoch(model, data, criterion, device, dtype)
        val_s = time.time() - t_val
        dices_all = torch.cat(dices)
        rec = {
            "epoch": epoch,
            "train_loss": total_loss / n_seen,
            "train_dice": float(dices_all.mean()),
            "train_dice_n_images": int(len(dices_all)),
            **val,
            "lr": lr,
            "seconds": time.time() - t0,
            "train_seconds": train_s,
            "val_seconds": val_s,
            "steady_step_seconds": steady,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
        }
        if not all(math.isfinite(v) for v in rec.values() if isinstance(v, float)):
            raise RuntimeError(f"non-finite value in history at epoch {epoch}: {rec}")
        history.append(rec)
        if epoch == 1:
            first_losses = step_losses
            log(
                f"[{run_id}] epoch 1 train loss, first 5 steps {[round(v, 4) for v in step_losses[:5]]}, last 5 {[round(v, 4) for v in step_losses[-5:]]}"
            )
        is_best = stopper.update(epoch, rec["val_dice"], rec["val_loss"])
        if is_best:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "run_id": run_id,
                    "epoch": epoch,
                    "model": cfg["model"],
                    "task": "seg",
                },
                best_path,
            )
        log(
            f"[{run_id}] epoch {epoch:2d} train loss {rec['train_loss']:.4f} dice {rec['train_dice']:.4f} | val loss {rec['val_loss']:.4f} "
            f"dice {rec['val_dice']:.4f} FP rate {rec['val_fp_rate']:.4f} | lr {rec['lr']:.2e} | {rec['seconds']:.1f} s (val {val_s:.1f}) | "
            f"VRAM {rec['peak_vram_gb'] or 0:.2f} GB{' *' if is_best else ''}"
        )
        if stopper.should_stop and epoch < epochs:
            early_stop_epoch = epoch
            log(f"[{run_id}] early stop at epoch {epoch} (best {stopper.best_epoch})")
            break
    train_seconds_total = time.time() - t_start

    # ---- val predictions of the best checkpoint, through the evaluation code
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    env = SegEvalEnv(
        experiments_md=dirs.experiments_md,
        models_dir=dirs.models,
        metrics_dir=dirs.metrics,
        predictions_dir=dirs.predictions,
    )
    t_eval = time.time()
    eval_json, ev = run_seg_eval(run_id, "val", env=env)
    eval_seconds = time.time() - t_eval

    last = history[-1]
    epoch_s = (
        last["steady_step_seconds"] * steps + last["val_seconds"] if last["steady_step_seconds"] else last["seconds"]
    )
    best = history[stopper.best_epoch - 1]
    metrics_path = dirs.metrics / f"{run_id}.json"
    metrics = {
        "task": "seg",
        "label": cfg.get("label"),
        "model": {**cfg["model"], "parameters": n_params},
        "loss": {"name": cfg["loss"]["name"], "bce_weight": cfg["loss"]["bce_weight"], "formula": criterion.formula},
        **data.info,
        "size_tertiles": tertiles,
        "best_epoch": stopper.best_epoch,
        "early_stop_epoch": early_stop_epoch,
        "stop_epoch": len(history),
        "max_epochs": epochs,
        "best_val": {k: best[k] for k in ("val_loss", "val_dice", "val_iou", "val_fp_rate")},
        "val_eval": {
            "json": eval_json.name,
            "min_area": ev["min_area"],
            "mean_dice_tumor": ev["raw"]["tumor"]["overall"]["dice"]["mean"],
            "mean_iou_tumor": ev["raw"]["tumor"]["overall"]["iou"]["mean"],
            "no_tumor_fp_rate": ev["raw"]["no_tumor"]["overall"]["fp_rate"],
            "abs_diff_dice_vs_best_epoch": abs(ev["raw"]["tumor"]["overall"]["dice"]["mean"] - best["val_dice"]),
            "masks_bytes": ev["masks"]["bytes"],
            "masks_path": ev["masks"]["path"],
            "seconds": eval_seconds,
        },
        "epoch1_step_losses": first_losses,
        "all_losses_finite": True,
        "history": history,
        "timing": {
            "first_epoch_seconds": history[0]["seconds"],
            "steady_epoch_seconds_estimate": epoch_s,
            "projected_minutes_60_epochs": 60 * epoch_s / 60,
            f"projected_minutes_{TYPICAL_STOP_EPOCHS}_epochs": TYPICAL_STOP_EPOCHS * epoch_s / 60,
            "train_seconds_total": train_seconds_total,
            "peak_vram_gb": max(h["peak_vram_gb"] or 0 for h in history),
        },
        "recipe_out_of_range": bad,
        "amp_dtype": str(dtype),
        "deterministic_algorithms": bool(tc["deterministic"]),
        "red_flag_val_dice_ge_95": bool(best["val_dice"] >= 0.95),
    }
    artifacts = [str(p).replace(str(REPORTS.parent) + "/", "") for p in (metrics_path, eval_json, best_path)]
    write_metrics_json(
        metrics_path,
        run_id=run_id,
        phase=phase_of(run_id, PHASE),
        task="SEG",
        cfg=cfg,
        metrics=metrics,
        artifacts=artifacts,
        split=f"dev fold {fold} validation",
    )
    shutil.copyfile(metrics_path, model_dir / "metrics.json")
    log(
        f"[{run_id}] best epoch {stopper.best_epoch}: val mean Dice {best['val_dice']:.4f}; {train_seconds_total:.0f} s training -> {metrics_path}"
    )
    if metrics["red_flag_val_dice_ge_95"]:
        log(f"[{run_id}] RED FLAG (L8): val mean Dice >= 0.95 -> write a LEAKAGE CHECK paragraph in the phase log")
    log_file.close()
    return run_id


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--overwrite", action="store_true", help="redo an existing run ID (its own outputs only)")
    ap.add_argument("--override", action="append", default=[], metavar="key=value", nargs="+")
    a = ap.parse_args(argv)
    train_seg(
        load_seg_config(a.config, [x for group in a.override for x in group]), a.fold, a.run_id, overwrite=a.overwrite
    )


if __name__ == "__main__":
    main()
