"""Forward pass and mask storage for segmentation. One code path for per-epoch validation and for ``btmri.eval``.

Saved masks are the binary masks at threshold 0.5 BEFORE any small-component removal, bit-packed (1 bit per pixel) and
compressed, so min-area choices, figures and pipeline numbers can be recomputed without running the network again.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

from btmri.train.engine import autocast

THRESHOLD = 0.5                      # fixed (D-012); never tuned
LOGIT_THRESHOLD = 0.0                # sigmoid(x) > 0.5  <=>  x > 0
SHAPE_KEY = "__shape__"
CF_PREFIX = "cf/"                    # masks predicted on the resolution-counterfactual copy


def binarize_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits > LOGIT_THRESHOLD


@torch.no_grad()
def predict_masks(model: nn.Module, loader, device: torch.device, dtype: torch.dtype,
                  criterion: nn.Module | None = None) -> tuple[np.ndarray, np.ndarray | None, list[str], float | None, list]:
    """Eval-mode pass over a non-shuffled loader of (image, target, name).

    ``target`` is a mask tensor (Nx1xHxW) or, for the counterfactual loader, a per-image flag (N,).
    Returns (predicted masks NxHxW bool, ground-truth masks or None, names, mean loss over images or None, flags).
    The loss is the batch loss weighted by batch size (the Dice term is batch-aggregated, so the fixed order matters).
    """
    model.eval()
    preds, gts, names, flags = [], [], [], []
    loss_sum, n = 0.0, 0
    for x, y, b in loader:
        with autocast(device, dtype):
            out = model(x.to(device, non_blocking=True))
        out = out.float()
        y = torch.as_tensor(y)
        if y.ndim == 4:
            if criterion is not None:
                loss_sum += float(criterion(out, y.to(device, non_blocking=True))) * len(b)
            gts.append((y[:, 0] > 0.5).numpy())
        else:
            flags += y.tolist()
        preds.append(binarize_logits(out[:, 0]).cpu().numpy())
        names += list(b)
        n += len(b)
    loss = loss_sum / n if criterion is not None and gts else None
    return np.concatenate(preds), np.concatenate(gts) if gts else None, names, loss, flags


def save_masks(path: str | Path, masks: Mapping[str, np.ndarray]) -> Path:
    """Write {image_id: 2-D bool mask} bit-packed + compressed; all masks share one shape, stored under ``__shape__``."""
    if not masks:
        raise ValueError("no masks to save")
    shapes = {m.shape for m in masks.values()}
    if len(shapes) != 1:
        raise ValueError(f"masks of different shapes: {shapes}")
    packed = {k: np.packbits(np.asarray(m, bool).ravel()) for k, m in masks.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:                      # a file handle stops numpy from appending a second ".npz"
        np.savez_compressed(fh, **{SHAPE_KEY: np.array(shapes.pop())}, **packed)
    return path


def load_masks(path: str | Path, prefix: str = "") -> dict[str, np.ndarray]:
    """{image_id: bool mask}. ``prefix=""`` gives the normal predictions, ``prefix="cf/"`` the counterfactual ones."""
    with np.load(path) as z:
        shape = tuple(int(v) for v in z[SHAPE_KEY])
        size = shape[0] * shape[1]
        out = {}
        for key in z.files:
            if key == SHAPE_KEY or key.startswith(CF_PREFIX) != (prefix == CF_PREFIX):
                continue
            out[key[len(prefix):]] = np.unpackbits(z[key], count=size).reshape(shape).astype(bool)
    return out
