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


def worker_init_fn(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive numpy/random seeds from torch's per-worker seed.

    Why: each worker is a separate process; without this, augmentations could repeat across workers.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
