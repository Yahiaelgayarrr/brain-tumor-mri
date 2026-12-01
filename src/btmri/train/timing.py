"""Per-step timing for planning: ``python -m btmri.train.timing --config configs/cls_base.yaml --run-id P3-ENV-001``.

Times real training steps (fold-0 train rows, train augmentation, batch from the config, forward + backward + AdamW step) and
eval-mode validation batches for efficientnet_b0, resnet50 and small_cnn. No model is saved and no metric is computed: these are
planning numbers. The first model is also timed with deterministic algorithms off (CLAUDE.md §10: report if they cost > 20%).
"""

from __future__ import annotations

import argparse
import math
import time

import torch
from torch import nn

from btmri.models import build_model, count_parameters
from btmri.train.data import build_data
from btmri.train.engine import amp_dtype, autocast
from btmri.utils.config import load_run_config
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import METRICS
from btmri.utils.seed import set_seed

MODELS_TIMED = ("efficientnet_b0", "resnet50", "small_cnn")
WARMUP_STEPS, TIMED_STEPS, TIMED_VAL_BATCHES = 10, 50, 15


def _batches(loader):
    while True:
        yield from loader


def time_model(name: str, cfg: dict, deterministic: bool = True) -> dict:
    """Seconds per training step and per validation batch, peak VRAM, and the epoch estimate that follows from them."""
    set_seed(int(cfg["seed"]))
    if not deterministic:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
    data = build_data(cfg, 0)
    device, dtype = torch.device("cuda"), amp_dtype()
    model = build_model(name, len(data.spec.order), cfg["model"]["pretrained"], cfg["model"]["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    stream = _batches(data.train_loader)
    t0 = 0.0
    for step in range(WARMUP_STEPS + TIMED_STEPS):
        if step == WARMUP_STEPS:
            torch.cuda.synchronize()
            t0 = time.time()
        x, y, _ = next(stream)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with autocast(device, dtype):
            out = model(x)
        loss_fn(out.float(), y).backward()
        opt.step()
    torch.cuda.synchronize()
    s_step = (time.time() - t0) / TIMED_STEPS
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    model.eval()
    stream = _batches(data.val_loader)
    with torch.no_grad():
        next(stream)
        t0 = time.time()
        for _ in range(TIMED_VAL_BATCHES):
            x = next(stream)[0].to(device, non_blocking=True)
            with autocast(device, dtype):
                model(x)
        torch.cuda.synchronize()
        s_val = (time.time() - t0) / TIMED_VAL_BATCHES
    n_val_batches = len(data.val_loader)
    epoch_s = s_step * len(data.train_loader) + s_val * n_val_batches
    rec = {
        "model": name,
        "deterministic_algorithms": deterministic,
        "parameters": count_parameters(model)["total"],
        "batch_size": cfg["train"]["batch_size"],
        "num_workers": cfg["train"]["num_workers"],
        "train_steps_per_epoch": len(data.train_loader),
        "val_batches": n_val_batches,
        "seconds_per_train_step": s_step,
        "seconds_per_val_batch": s_val,
        "estimated_epoch_seconds": epoch_s,
        "estimated_minutes_30_epochs": math.ceil(epoch_s * cfg["train"]["epochs"] / 6) / 10,
        "peak_vram_allocated_gb": peak,
        "peak_vram_reserved_gb": reserved,
    }
    del model, opt, data, stream
    torch.cuda.empty_cache()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    cfg = load_run_config(a.config)
    results = {name: time_model(name, cfg) for name in MODELS_TIMED}
    first = MODELS_TIMED[0]
    off = time_model(first, cfg, deterministic=False)
    cost = results[first]["seconds_per_train_step"] / off["seconds_per_train_step"] - 1.0
    metrics = {
        "warmup_steps": WARMUP_STEPS,
        "timed_train_steps": TIMED_STEPS,
        "timed_val_batches": TIMED_VAL_BATCHES,
        "epochs_assumed": cfg["train"]["epochs"],
        "models": results,
        "deterministic_check": {
            "model": first,
            "non_deterministic": off,
            "deterministic_cost_fraction": cost,
            "exceeds_20_percent": cost > 0.20,
        },
    }
    out = write_metrics_json(
        METRICS / "p3_step_timing.json",
        run_id=a.run_id,
        phase=3,
        task="ENV",
        cfg=cfg,
        metrics=metrics,
        artifacts=["reports/metrics/p3_step_timing.json"],
        split="dev fold 0 (timing only, nothing evaluated)",
    )
    for r in [*results.values(), off]:
        print(
            f"{r['model']:16s} det={r['deterministic_algorithms']!s:5s} {r['seconds_per_train_step'] * 1000:6.1f} ms/step "
            f"epoch ~{r['estimated_epoch_seconds']:5.1f} s  peak {r['peak_vram_allocated_gb']:.2f} GB"
        )
    print(f"deterministic cost {cost:+.1%} -> {out}")


if __name__ == "__main__":
    main()
