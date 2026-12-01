"""Train one classifier on one dev fold (D-009, D-010, D-014).

``python -m btmri.train.classify --config configs/cls_base.yaml --fold 0 [--train-fraction f] [--override key=value ...]``

Outputs: models/<run_id>/{best.pt, config.yaml, metrics.json}, reports/metrics/<run_id>.json and <run_id>_history.json,
reports/predictions/<run_id>_val.parquet, logs/<run_id>.log. Only dev rows are read (the datasets refuse anything else, L1).
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from btmri.eval.metrics import classification_panel, decide_argmax, macro_f1
from btmri.eval.predictions import predictions_frame, sample_info
from btmri.models import build_model, count_parameters
from btmri.train.data import build_data
from btmri.train.engine import EarlyStopper, amp_dtype, lr_factor, predict, train_one_epoch
from btmri.train.runs import claim_repro_id, phase_of, reserve_run_id
from btmri.utils.config import load_run_config, out_of_range
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import DOCS, LOGS, METRICS, MODELS, REPORTS
from btmri.utils.seed import set_seed

RED_FLAG_ACCURACY = 0.99  # CLAUDE.md L8 (tumor task only)
ETA_AFTER_STEPS = 20


@dataclass
class TrainDirs:
    """Where a run writes (overridable so that code-path checks never touch the real folders)."""

    models: Path = MODELS
    metrics: Path = METRICS
    predictions: Path = REPORTS / "predictions"
    logs: Path = LOGS
    experiments_md: Path = DOCS / "03_EXPERIMENTS.md"


def _val_loss(logits: np.ndarray, labels: np.ndarray, smoothing: float) -> float:
    """Unweighted cross-entropy with the training label smoothing, so val losses compare across imbalance strategies."""
    return float(
        nn.functional.cross_entropy(
            torch.from_numpy(logits), torch.from_numpy(labels).long(), label_smoothing=smoothing
        )
    )


def train_run(cfg: dict, fold: int, dirs: TrainDirs | None = None, run_id: str | None = None) -> str:
    """Train, keep the best-val checkpoint, write all outputs; returns the run ID. ``run_id`` is only for P7 retraining."""
    dirs = dirs or TrainDirs()
    tc, seed = cfg["train"], int(cfg["seed"])
    set_seed(seed)
    data = build_data(cfg, fold)
    spec, order, k = data.spec, list(data.spec.order), len(data.spec.order)
    kind = cfg.get("run_kind") or ("BAS" if cfg["model"]["name"] == "small_cnn" else spec.run_kind)
    run_id = (
        claim_repro_id(run_id, kind, dirs.models)
        if run_id
        else reserve_run_id(kind, dirs.models, [dirs.metrics, dirs.predictions], dirs.experiments_md)
    )
    model_dir = dirs.models / run_id
    dirs.logs.mkdir(parents=True, exist_ok=True)
    log_file = (dirs.logs / f"{run_id}.log").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    cfg = {**cfg, "run_id": run_id, "fold": int(fold)}
    (model_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = amp_dtype()
    model = build_model(cfg["model"]["name"], k, cfg["model"]["pretrained"], cfg["model"]["dropout"]).to(device)
    n_params = count_parameters(model)
    bad = out_of_range(cfg)
    log(
        f"[{run_id}] task={spec.name} order={order} model={cfg['model']['name']} params={n_params['total']:,} fold={fold} "
        f"n_train={data.info['n_train']} n_val={data.info['n_val']} device={device} amp={dtype}"
    )
    log(
        f"[{run_id}] dropped plane_label_noisy: train {data.info['n_train_dropped_plane_noisy']}, val {data.info['n_val_dropped_plane_noisy']}"
    )
    log(f"[{run_id}] train class counts {data.info['train_class_counts']}")
    applied = tc["imbalance"] == "class_weighted_ce"
    log(
        f"[{run_id}] imbalance={tc['imbalance']}; class weights (training fold only) "
        f"{ {c: round(w, 4) for c, w in data.info['class_weights_from_training_rows'].items()} } applied_to_loss={applied}"
    )
    if bad:
        log(f"[{run_id}] WARNING: recipe outside the pre-registered ranges: {bad}")

    weight = data.class_weights.to(device) if applied else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=tc["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = len(data.train_loader)
    total_steps, warmup = steps * tc["epochs"], steps * tc["warmup_epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16 and device.type == "cuda")
    stopper = EarlyStopper(tc["patience"])
    history: list[dict] = []
    best_path = model_dir / "best.pt"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    early_stop_epoch = None
    first_epoch_losses: list[float] = []

    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.time()

        def eta(step: int) -> None:
            if epoch == 1 and step + 1 == min(ETA_AFTER_STEPS, steps):
                per_epoch = (time.time() - t0) / (step + 1) * steps
                log(
                    f"[{run_id}] ETA: ~{per_epoch:.0f} s per epoch, ≤ {per_epoch * tc['epochs'] / 60:.1f} min for {tc['epochs']} epochs "
                    "(first steps include loader start-up; early stopping can end sooner)"
                )

        tr = train_one_epoch(
            model, data.train_loader, criterion, optimizer, scheduler, scaler, device, dtype, k, on_step=eta
        )
        if epoch == 1:  # start-of-training check: how the loss falls during warm-up
            first_epoch_losses = tr["step_losses"]
            log(f"[{run_id}] epoch 1 train loss, steps 1-10: {[round(v, 4) for v in first_epoch_losses[:10]]}")
            log(f"[{run_id}] epoch 1 train loss, last 10 steps: {[round(v, 4) for v in first_epoch_losses[-10:]]}")
        logits, labels, _ = predict(model, data.val_loader, device, dtype)
        val_pred = logits.argmax(1)
        rec = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_macro_f1": macro_f1(tr["labels"], tr["preds"], k),
            "val_loss": _val_loss(logits, labels, tc["label_smoothing"]),
            "val_macro_f1": macro_f1(labels, val_pred, k),
            "val_accuracy": float((labels == val_pred).mean()),
            "lr": tr["lr"],
            "seconds": time.time() - t0,
            "samples_seen_per_class": dict(zip(order, tr["seen_per_class"])),
        }
        if not all(math.isfinite(v) for v in rec.values() if isinstance(v, float)):
            raise RuntimeError(f"non-finite value in history at epoch {epoch}: {rec}")
        history.append(rec)
        is_best = stopper.update(epoch, rec["val_macro_f1"], rec["val_loss"])
        if is_best:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "run_id": run_id,
                    "epoch": epoch,
                    "class_order": order,
                    "model": cfg["model"],
                    "task": spec.name,
                },
                best_path,
            )
        log(
            f"[{run_id}] epoch {epoch:2d} train loss {rec['train_loss']:.4f} f1 {rec['train_macro_f1']:.4f} | val loss {rec['val_loss']:.4f} "
            f"f1 {rec['val_macro_f1']:.4f} acc {rec['val_accuracy']:.4f} | lr {rec['lr']:.2e} | {rec['seconds']:.1f} s | "
            f"seen {rec['samples_seen_per_class']}{' *' if is_best else ''}"
        )
        if stopper.should_stop and epoch < tc["epochs"]:
            early_stop_epoch = epoch
            log(f"[{run_id}] early stop at epoch {epoch} (best {stopper.best_epoch})")
            break

    # ---- best checkpoint: val and train-fold metrics in eval mode, no augmentation
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["state_dict"])
    v_logits, v_labels, v_names = predict(model, data.val_loader, device, dtype)
    t_logits, t_labels, _ = predict(model, data.train_eval_loader, device, dtype)
    assert v_names == data.val_ds.basenames, "validation order changed"

    pred_df = predictions_frame(
        v_names, v_labels, v_logits, order, "split_group", data.val_rows["split_group"], sample_info(v_names, cfg)
    )
    dirs.predictions.mkdir(parents=True, exist_ok=True)
    pred_path = dirs.predictions / f"{run_id}_val.parquet"
    pred_df.to_parquet(pred_path, index=False)

    def panel(logits: np.ndarray, labels: np.ndarray) -> dict:
        probs = torch.softmax(torch.from_numpy(logits).double(), 1).numpy()
        out = classification_panel(labels, probs, decide_argmax(probs), order)
        out["loss"] = _val_loss(logits, labels, tc["label_smoothing"])
        return out

    val_panel, train_panel = panel(v_logits, v_labels), panel(t_logits, t_labels)
    red_flag = spec.name == "tumor4" and val_panel["accuracy"] >= RED_FLAG_ACCURACY
    metrics = {
        "task": spec.name,
        "class_order": order,
        "model": {**cfg["model"], "parameters": n_params},
        "decision_rule": "argmax",
        **data.info,
        "imbalance": {"strategy": tc["imbalance"], "class_weights_applied_to_loss": applied},
        "epoch1_step_losses": first_epoch_losses,
        "best_epoch": stopper.best_epoch,
        "early_stop_epoch": early_stop_epoch,
        "epochs_run": len(history),
        "max_epochs": tc["epochs"],
        "val": val_panel,
        "train_eval_no_augmentation": train_panel,
        "train_minus_val_macro_f1": train_panel["macro_f1"] - val_panel["macro_f1"],
        "red_flag_val_accuracy_ge_99": red_flag,
        "recipe_out_of_range": bad,
        "amp_dtype": str(dtype),
        "deterministic_algorithms": True,
        "seconds_total": time.time() - t_start,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
    }

    metrics_path = dirs.metrics / f"{run_id}.json"
    history_path = dirs.metrics / f"{run_id}_history.json"
    artifacts = [str(p) for p in (metrics_path, history_path, pred_path, best_path)]
    artifacts = [a.replace(str(REPORTS.parent) + "/", "") for a in artifacts]
    split = f"dev fold {fold} validation"
    write_metrics_json(
        history_path,
        run_id=run_id,
        phase=phase_of(run_id, 3),
        task=kind,
        cfg=cfg,
        metrics={"history": history},
        artifacts=artifacts,
        split=split,
    )
    write_metrics_json(
        metrics_path,
        run_id=run_id,
        phase=phase_of(run_id, 3),
        task=kind,
        cfg=cfg,
        metrics=metrics,
        artifacts=artifacts,
        split=split,
    )
    shutil.copyfile(metrics_path, model_dir / "metrics.json")
    log(
        f"[{run_id}] best epoch {stopper.best_epoch}: val macro-F1 {val_panel['macro_f1']:.4f}, train (eval mode) {train_panel['macro_f1']:.4f}; "
        f"{metrics['seconds_total']:.0f} s, peak VRAM {metrics['peak_vram_gb']} GB -> {metrics_path}"
    )
    if red_flag:
        log(f"[{run_id}] RED FLAG (L8): val accuracy >= 99% -> write a LEAKAGE CHECK paragraph in the phase log")
    log_file.close()
    return run_id


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--train-fraction", type=float, default=None)
    ap.add_argument("--override", action="append", default=[], metavar="key=value", nargs="+")
    a = ap.parse_args(argv)
    overrides = [x for group in a.override for x in group]
    if a.train_fraction is not None:
        overrides.append(f"train.train_fraction={a.train_fraction}")
    train_run(load_run_config(a.config, overrides), a.fold)


if __name__ == "__main__":
    main()
