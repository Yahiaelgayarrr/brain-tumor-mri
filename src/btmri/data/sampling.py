"""Class-imbalance helpers (D-008): inverse-frequency weights and a WeightedRandomSampler, computed on the TRAINING fold only (L4).

Why: P3 compares none / class-weighted CE / weighted sampling. Both options need class counts; taking them from the training rows
alone keeps validation (and test) out of anything that is "fitted".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler


def class_counts(train_rows: pd.DataFrame, order: list[str], col: str = "class_code") -> np.ndarray:
    """Number of training rows per class, in ``order``. Raises if a class is absent (a zero count has no inverse)."""
    n = train_rows[col].value_counts().reindex(order).fillna(0).to_numpy(float)
    if (n == 0).any():
        raise ValueError(f"class without training rows: {dict(zip(order, n))}")
    return n


def class_weights(train_rows: pd.DataFrame, order: list[str], col: str = "class_code") -> torch.Tensor:
    """Inverse-frequency weights, normalized so they SUM TO K (number of classes), i.e. a perfectly balanced set gives all 1.0.

    w_c = (1/n_c) / sum_k (1/n_k) * K. Meant for ``CrossEntropyLoss(weight=...)``."""
    inv = 1.0 / class_counts(train_rows, order, col)
    return torch.tensor(inv / inv.sum() * len(order), dtype=torch.float32)


def sample_weights(train_rows: pd.DataFrame, order: list[str], col: str = "class_code") -> torch.Tensor:
    """Per-image weight = 1 / (count of its class): every class has the same total weight, so draws are class-balanced."""
    n = dict(zip(order, class_counts(train_rows, order, col)))
    return torch.tensor([1.0 / n[c] for c in train_rows[col]], dtype=torch.double)


def weighted_sampler(
    train_rows: pd.DataFrame, order: list[str], seed: int = 42, col: str = "class_code"
) -> WeightedRandomSampler:
    """WeightedRandomSampler with replacement, one epoch = len(train_rows) draws, seeded generator (reproducible)."""
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        sample_weights(train_rows, order, col), num_samples=len(train_rows), replacement=True, generator=g
    )


def samples_seen_per_class(loader: DataLoader, n_epochs: int, n_classes: int) -> np.ndarray:
    """Counts of images per class that the loader's sampler would serve in ``n_epochs`` epochs -> array (n_epochs, n_classes).

    It walks the sampler's INDICES and looks the labels up in ``dataset.labels``; no image is loaded, so the P3 before/after figure
    costs milliseconds instead of a full pass over the data."""
    labels = np.asarray(loader.dataset.labels)
    out = np.zeros((n_epochs, n_classes), int)
    for e in range(n_epochs):
        idx = np.fromiter((i for batch in loader.batch_sampler for i in batch), int)
        out[e] = np.bincount(labels[idx], minlength=n_classes)
    return out
