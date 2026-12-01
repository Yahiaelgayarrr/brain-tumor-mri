"""Reproducibility helpers (CLAUDE.md §10)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> int:
    """Seed python, numpy, torch and CUDA, and make cuDNN deterministic-friendly.

    Why: every reported number must be reproducible. ``benchmark=False`` stops cuDNN from
    auto-picking non-deterministic kernels; ``warn_only`` keeps ops without a deterministic
    implementation working but warns instead of crashing.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: reseed ``random``, numpy, torch AND the dataset's albumentations transform in this worker.

    Why: each worker is a forked copy of the main process. Python/numpy states and, since albumentations 2.x, the random generator
    inside ``A.Compose`` are copied as they were, so without this every worker would draw the SAME augmentation sequence (same
    index -> same flip/rotation in every worker). ``torch.initial_seed()`` is ``base_seed + worker_id`` (base_seed comes from the
    loader's seeded generator), so seeds differ per worker yet repeat exactly for the same loader seed.
    """
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    info = torch.utils.data.get_worker_info()
    t = getattr(getattr(info, "dataset", None), "transform", None)
    if t is not None and hasattr(t, "set_random_seed"):
        t.set_random_seed(seed)


worker_init_fn = seed_worker  # backwards-compatible name (P2.6)


def make_loader(
    dataset, batch_size: int, shuffle: bool, seed: int, num_workers: int, sampler=None, **kwargs
) -> torch.utils.data.DataLoader:
    """DataLoader with a seeded ``torch.Generator`` and :func:`seed_worker`: same seed -> same batches, different workers -> different augmentations.

    With ``sampler`` the ``shuffle`` flag is ignored (the sampler decides the order). ``pin_memory`` defaults to True and
    ``persistent_workers`` to True when ``num_workers`` > 0 (CLAUDE.md §3); ``kwargs`` (drop_last, ...) go to DataLoader.
    """
    kwargs.setdefault("pin_memory", True)
    kwargs.setdefault("persistent_workers", num_workers > 0)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        **kwargs,
    )
