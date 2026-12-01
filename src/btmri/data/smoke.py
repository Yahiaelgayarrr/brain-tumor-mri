"""P2.6 step 6: one-batch GPU smoke tests for the three loaders (run P2-SPL-008 -> reports/metrics/p2_loader_smoke.json; the P2-SPL-007 record is kept under ``history``).

Each case: dev fold-0 TRAIN rows, train transforms, DataLoader (workers 4, pin_memory, persistent_workers, seeded workers), bf16 autocast,
forward + loss + backward, NO optimizer step (no weight is trained, nothing is evaluated). Records shapes, dtypes, label / mask value
ranges, peak VRAM and seconds. A pretrained-weight download failure must stop the task (QUESTION), so errors are not swallowed.
"""

from __future__ import annotations

import json
import time

import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn.functional as Fn

from btmri.data.datasets import ClassificationDataset, PlaneDataset, SegmentationDataset, fold_split
from btmri.data.transforms import build_transform
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.seed import make_loader, set_seed

RUN_ID = "P2-SPL-008"
OUT = "reports/metrics/p2_loader_smoke.json"


def run_case(name: str, ds, batch: int, model: torch.nn.Module, loss_fn, cfg: dict, seed: int) -> dict:
    """One batch through ``model`` with bf16 autocast; returns the record for the JSON."""
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    lc = cfg["data"]["loader"]
    loader = make_loader(
        ds,
        batch,
        shuffle=True,
        seed=seed,
        num_workers=lc["num_workers"],
        pin_memory=lc["pin_memory"],
        persistent_workers=lc["persistent_workers"],
        drop_last=True,
    )
    x, y, names = next(iter(loader))
    model = model.to(dev).train()
    x = x.to(dev, non_blocking=True)
    y = y.to(dev, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
        loss = loss_fn(out, y)
    loss.backward()
    torch.cuda.synchronize()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    rec = {
        "name": name,
        "n_rows": len(ds),
        "batch": batch,
        "x_shape": list(x.shape),
        "x_dtype": str(x.dtype),
        "x_min": float(x.min()),
        "x_max": float(x.max()),
        "y_shape": list(y.shape),
        "y_dtype": str(y.dtype),
        "y_min": float(y.min()),
        "y_max": float(y.max()),
        "y_unique": sorted(torch.unique(y).tolist())[:10],
        "out_shape": list(out.shape),
        "out_dtype": str(out.dtype),
        "loss": float(loss.detach()),
        "loss_finite": bool(torch.isfinite(loss.detach())),
        "n_params_with_grad": len(grads),
        "grads_finite": all(bool(torch.isfinite(g).all()) for g in grads),
        "n_basenames": len(names),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        "seconds": time.time() - t0,
    }
    del loader, model, x, y, out, loss
    torch.cuda.empty_cache()
    return rec


def main() -> None:
    cfg = load_config("configs/preprocess.yaml")
    seed = int(cfg["seed"])
    set_seed(seed)
    tr, _ = fold_split(0)
    t = build_transform(cfg, train=True)
    cases = []
    ds = ClassificationDataset(tr, cfg, t)
    cases.append(
        run_case(
            "classification_efficientnet_b0",
            ds,
            32,
            timm.create_model("efficientnet_b0", pretrained=True, num_classes=4),
            lambda o, y: Fn.cross_entropy(o.float(), y),
            cfg,
            seed,
        )
    )
    ds = SegmentationDataset(tr, cfg, t, include_empty=True)
    cases.append(
        run_case(
            "segmentation_unet_resnet34_include_empty",
            ds,
            8,
            smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1),
            lambda o, y: Fn.binary_cross_entropy_with_logits(o.float(), y),
            cfg,
            seed,
        )
    )
    ds = PlaneDataset(tr, cfg, t)
    cases.append(
        run_case(
            "plane_efficientnet_b0",
            ds,
            32,
            timm.create_model("efficientnet_b0", pretrained=True, num_classes=3),
            lambda o, y: Fn.cross_entropy(o.float(), y),
            cfg,
            seed,
        )
    )
    peak = max(c["peak_vram_gb"] for c in cases)
    ok = all(c["loss_finite"] and c["grads_finite"] for c in cases) and peak < 8.0
    metrics = {
        "split": "dev fold-0 train rows",
        "image_variant": cfg["data"]["image_variant"],
        "autocast": "bfloat16",
        "optimizer_step": False,
        "cases": cases,
        "peak_vram_gb_max": peak,
        "vram_budget_gb": 8.0,
        "all_passed": ok,
    }
    old = repo_path(OUT)
    prev = json.loads(old.read_text()) if old.exists() else None
    out = write_metrics_json(
        repo_path(OUT),
        run_id=RUN_ID,
        phase=2,
        task="SPL",
        cfg=cfg,
        metrics=metrics,
        artifacts=["reports/metrics/p2_loader_smoke.json"],
        split="dev fold 0",
    )
    if prev is not None:  # keep earlier blocks (P2-SPL-007: transforms before A12) next to the new one
        rec = json.loads(out.read_text())
        hist = dict(prev.get("history", {}))
        if prev["run_id"] != RUN_ID:
            prev.pop("history", None)
            hist[prev["run_id"]] = prev
        rec["history"] = hist
        out.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    for c in cases:
        print(
            c["name"],
            c["x_shape"],
            c["y_shape"],
            c["out_shape"],
            f"vram {c['peak_vram_gb']:.2f} GB",
            f"{c['seconds']:.1f}s",
            "loss",
            round(c["loss"], 3),
        )
    print("all_passed", ok, out)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
