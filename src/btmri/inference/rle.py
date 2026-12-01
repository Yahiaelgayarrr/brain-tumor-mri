"""Run-length encoding of a binary mask for the command-line output (P8a.4).

Why not COCO RLE: it needs pycocotools, which is not an allowed library. This is the plain version: the mask is read
row by row (C order), and the result is the alternating run lengths, starting with a run of zeros (so a mask that
starts with a 1 begins with a 0-length run). It is exact, tiny for a single blob, and easy to check by hand.
"""

from __future__ import annotations

import numpy as np


def encode(mask: np.ndarray) -> dict:
    """{"shape": [h, w], "counts": [...]} for a 2-D mask (anything non-zero is foreground)."""
    if mask.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {mask.shape}")
    flat = (mask != 0).ravel()
    if flat.size == 0:
        return {"shape": [int(mask.shape[0]), int(mask.shape[1])], "counts": []}
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    edges = np.concatenate([[0], change, [flat.size]])
    counts = np.diff(edges).tolist()
    if flat[0]:
        counts = [0, *counts]
    return {"shape": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(c) for c in counts]}


def decode(rle: dict) -> np.ndarray:
    """Inverse of :func:`encode`: a bool mask of ``rle["shape"]``."""
    h, w = rle["shape"]
    counts = rle["counts"]
    if sum(counts) != h * w:
        raise ValueError(f"run lengths add up to {sum(counts)}, expected {h * w}")
    values = np.arange(len(counts)) % 2 == 1  # run 0 = zeros, run 1 = ones, ...
    return np.repeat(values, counts).reshape(h, w)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two bool masks of one shape; both empty = 1.0 (nothing to find, nothing found), one empty = 0.0
    (D-012)."""
    if a.shape != b.shape:
        raise ValueError(f"mask shapes differ: {a.shape} vs {b.shape}")
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * int(np.logical_and(a, b).sum()) / total
