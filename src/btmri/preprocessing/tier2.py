"""P2.3 tier-2 "likely same subject" features (D-005 tier 2, D-018 item 1iii): frozen ImageNet-pretrained CNN, global average pool.

``python -m btmri.preprocessing.tier2 --config configs/splits.yaml`` embeds the 6,000 processed images (no training, no fitting
of anything on test images: the network is frozen and only embeds them) and writes ``data/processed/tier2_feats_resnet50.npy``
(float32, N x 2048, metadata order) plus ``.names.txt``.

Why centering: ReLU/GAP features are non-negative, so every pair of images has a large raw cosine (they share a big common
"mean feature"). Subtracting the mean over the official-train, non-excluded images removes that shared component, so the cosine
then measures how two images differ from the *typical training image*. The mean is computed on those rows only (CLAUDE.md L1/L4)
and applied to all 6,000 images. The raw (uncentered) cosine is kept for comparison.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from btmri.utils.metrics_io import load_config, repo_path
from btmri.utils.seed import set_seed


def centering_index(meta: pd.DataFrame) -> np.ndarray:
    """Positional rows used for the centering mean: official-train images not excluded by the ORIGINAL P2.1 list (D-019). Never a test row.

    The mean is frozen at the 4,994 rows of P2.3: the 59 CT images excluded later (A10/A11, P2.1b) stay in the centering set
    (they are official-train, so there is no leakage), because the tier-2 cosines, the split groups and the CT scores were all
    computed with that mean and must not move when the exclusion list grows. Those later rows are the ``non_mri_ct`` exclusions
    whose ``dup_cluster_t1`` is not c00260 (the original CT cluster). Without the extra columns (unit tests) it is plain
    ``~is_excluded``.
    """
    ex = meta["is_excluded"].to_numpy().astype(bool)
    if "exclusion_reason" in meta.columns and "dup_cluster_t1" in meta.columns:
        later = (
            ex & (meta["exclusion_reason"] == "non_mri_ct").to_numpy() & (meta["dup_cluster_t1"] != "c00260").to_numpy()
        )
        ex = ex & ~later
    idx = np.flatnonzero(((meta["split"] == "train").to_numpy()) & ~ex)
    assert (meta["split"].to_numpy()[idx] == "train").all()
    return idx


def center_and_normalise(feats: np.ndarray, mean: np.ndarray | None) -> np.ndarray:
    """(feats - mean) then L2-normalise each row (float32). ``mean=None`` gives the raw (uncentered) cosine embedding."""
    f = feats.astype(np.float64)
    if mean is not None:
        f = f - mean.astype(np.float64)
    n = np.linalg.norm(f, axis=1, keepdims=True)
    return (f / np.maximum(n, 1e-12)).astype(np.float32)


def fit_mean(feats: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Centering mean computed from ``rows`` only (float64 for a stable mean)."""
    return feats[rows].astype(np.float64).mean(axis=0)


def load_model(t: dict) -> tuple[torch.nn.Module, dict]:
    """timm backbone, ImageNet weights, frozen, ``num_classes=0`` (-> pooled 2048-d); also returns the exact weight tag."""
    import timm

    model = timm.create_model(t["backbone"], pretrained=t["pretrained"], num_classes=0)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pc = getattr(model, "pretrained_cfg", {}) or {}
    info = {
        "timm_version": timm.__version__,
        "backbone": t["backbone"],
        "weight_tag": pc.get("tag"),
        "architecture": pc.get("architecture"),
        "hf_hub_id": pc.get("hf_hub_id"),
        "num_features": int(model.num_features),
        "pretrained_mean": list(pc.get("mean", [])),
        "pretrained_std": list(pc.get("std", [])),
        "global_pool": "avg (timm default for resnet50, num_classes=0)",
    }
    assert list(info["pretrained_mean"]) == list(t["imagenet_mean"]) and list(info["pretrained_std"]) == list(
        t["imagenet_std"]
    )
    return model, info


@torch.no_grad()
def embed(model: torch.nn.Module, paths: list[str], t: dict, device: torch.device) -> np.ndarray:
    """Features of grayscale PNGs: 3-channel replicate, ImageNet mean/std, input_size x input_size, float32 (no autocast: determinism)."""
    mean = torch.tensor(t["imagenet_mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(t["imagenet_std"], device=device).view(1, 3, 1, 1)
    out, bs, size = [], int(t["batch_size"]), int(t["input_size"])
    t0 = time.time()
    for i in range(0, len(paths), bs):
        imgs = []
        for p in paths[i : i + bs]:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g.shape != (size, size):
                g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
            imgs.append(g)
        x = torch.from_numpy(np.stack(imgs)).to(device).float().div_(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
        out.append(model((x - mean) / std).float().cpu().numpy())
        done = min(i + bs, len(paths))
        if (i // bs) % 20 == 0 or done == len(paths):
            el = time.time() - t0
            print(
                f"  embed {done}/{len(paths)}  elapsed {el:.1f}s  ETA {el / done * (len(paths) - done):.1f}s",
                flush=True,
            )
    return np.concatenate(out).astype(np.float32)


def run(cfg: dict) -> dict:
    """Embed all 6,000 processed images and save features + names; returns the weight info for the JSON."""
    set_seed(int(cfg.get("seed", 42)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t = cfg["groups"]["tier2"]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    assert len(meta) == 6000 and meta["processed_path"].notna().all(), "run `make preprocess` first"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_model(t)
    model.to(dev)
    paths = [str(repo_path(p)) for p in meta["processed_path"]]
    print(f"tier-2 backbone {info['backbone']} weights {info['weight_tag']} on {dev}")
    feats = embed(model, paths, t, dev)
    assert feats.shape == (6000, info["num_features"]) and np.isfinite(feats).all()
    np.save(repo_path(t["feats_npy"]), feats)
    Path(repo_path(t["names_txt"])).write_text("\n".join(meta["basename"]) + "\n")
    import json

    repo_path(t["feats_npy"]).with_suffix(".info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"saved {t['feats_npy']} {feats.shape}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
