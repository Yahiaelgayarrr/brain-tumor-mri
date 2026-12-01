"""What do deterministic algorithms cost for the U-Net? ``python -m btmri.train.seg_timing --config configs/seg_base.yaml``

CLAUDE.md §10: keep them unless they make training more than 20% slower. Real training steps (fold-0 train rows only, train
augmentation, forward + backward + AdamW) are timed twice, deterministic on and off. No model is saved, no metric computed.
Writes reports/metrics/p4_seg_step_timing.json.
"""

from __future__ import annotations

import argparse
import time
import warnings

import torch

from btmri.models.seg import build_unet
from btmri.train.engine import amp_dtype
from btmri.train.seg_loss import SegLoss
from btmri.train.segment import build_seg_data, train_step
from btmri.utils.config import load_seg_config
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import METRICS
from btmri.utils.seed import set_seed

WARMUP_STEPS, TIMED_STEPS = 15, 80
LIMIT = 0.20


def _batches(loader):
    while True:
        yield from loader


def time_steps(cfg: dict, deterministic: bool) -> dict:
    set_seed(int(cfg["seed"]))
    if not deterministic:
        torch.use_deterministic_algorithms(
            False
        )  # the only difference: cudnn.benchmark stays False (§10), as in training
    data = build_seg_data(cfg, 0)
    device, dtype = torch.device("cuda"), amp_dtype()
    model = build_unet(cfg["model"]).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    criterion = SegLoss(cfg["loss"]["name"], cfg["loss"]["bce_weight"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stream = _batches(data.train_loader)
    t0 = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for step in range(WARMUP_STEPS + TIMED_STEPS):
            if step == WARMUP_STEPS:
                torch.cuda.synchronize()
                t0 = time.time()
            x, y, _ = next(stream)
            train_step(model, x, y, criterion, opt, scaler, device, dtype)
        torch.cuda.synchronize()
        per_step = (time.time() - t0) / TIMED_STEPS
    no_impl = sorted(
        {
            str(w.message).split(" does not have a deterministic")[0].strip()
            for w in caught
            if "does not have a deterministic implementation" in str(w.message)
        }
    )
    return {
        "seconds_per_step": per_step,
        "steps_per_epoch": data.info["steps_per_epoch"],
        "train_seconds_per_epoch_estimate": per_step * data.info["steps_per_epoch"],
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        "ops_without_deterministic_implementation": no_impl,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/seg_base.yaml")
    a = ap.parse_args(argv)
    cfg = load_seg_config(a.config)
    on, off = time_steps(cfg, True), time_steps(cfg, False)
    slowdown = on["seconds_per_step"] / off["seconds_per_step"] - 1.0
    metrics = {
        "deterministic_on": on,
        "deterministic_off": off,
        "slowdown_fraction": slowdown,
        "limit": LIMIT,
        "keep_deterministic": bool(slowdown <= LIMIT),
        "warmup_steps": WARMUP_STEPS,
        "timed_steps": TIMED_STEPS,
        "batch_size": cfg["train"]["batch_size"],
        "num_workers": cfg["train"]["num_workers"],
    }
    out = METRICS / "p4_seg_step_timing.json"
    write_metrics_json(
        out,
        run_id="P4-ENV-001",
        phase=4,
        task="ENV",
        cfg=cfg,
        metrics=metrics,
        artifacts=["reports/metrics/p4_seg_step_timing.json"],
        split="dev fold 0 train (timing only)",
    )
    print(
        f"deterministic on {on['seconds_per_step']:.4f} s/step, off {off['seconds_per_step']:.4f} s/step -> slowdown {slowdown:+.1%} "
        f"({'keep' if slowdown <= LIMIT else 'DISABLE'}); no deterministic implementation: {on['ops_without_deterministic_implementation']}"
    )
    print("->", out)


if __name__ == "__main__":
    main()
