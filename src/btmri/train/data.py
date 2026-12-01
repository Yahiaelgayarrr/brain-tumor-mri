"""Training / validation loaders for the tumor and plane tasks, assembled from the P2 pieces (nothing re-implemented).

Rows come only from ``fold_split(k)`` (dev set), transforms from ``build_transform``, class weights / sampler from
``btmri.data.sampling`` (training rows only, L4), worker seeding from ``btmri.utils.seed``. The trainer and the leakage test
(tests/test_no_test_in_train.py) call the same ``build_data``, so the test checks what training really reads.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from btmri.data.datasets import ClassificationDataset, PlaneDataset, fold_split
from btmri.data.sampling import class_counts, class_weights, weighted_sampler
from btmri.data.transforms import build_transform
from btmri.utils.seed import make_loader


@dataclass(frozen=True)
class TaskSpec:
    """What differs between the tumor task and the plane task."""

    name: str
    order: tuple[str, ...]
    label_col: str
    dataset_cls: type
    run_kind: str


def task_spec(cfg: dict) -> TaskSpec:
    """Class order always comes from the config (data.class_order / data.plane_order), never from code."""
    if cfg["task"] == "tumor4":
        return TaskSpec("tumor4", tuple(cfg["data"]["class_order"]), "class_code", ClassificationDataset, "CLS")
    if cfg["task"] == "plane":
        return TaskSpec("plane", tuple(cfg["data"]["plane_order"]), "plane_code", PlaneDataset, "PLN")
    raise ValueError(f"unknown task {cfg['task']!r}")


def train_transform(cfg: dict):
    """P2 train transform with the two ablation switches: ``aug.enabled`` (all augmentation) and ``aug.downscale``."""
    if not cfg["aug"]["enabled"]:
        return build_transform(cfg, train=False)
    c = deepcopy(cfg)
    if not cfg["aug"]["downscale"]:
        c["data"].get("augment", {}).pop("downscale", None)
    return build_transform(c, train=True)


def subsample_groups(
    rows: pd.DataFrame, fraction: float, label_col: str, seed: int = 42, group_col: str = "split_group"
) -> pd.DataFrame:
    """About ``fraction`` of the rows, stratified by class, with split groups kept whole (learning curve).

    A group counts towards its majority class. Per class the groups are shuffled once (seeded) and a prefix is taken whose size is
    closest to the target, so the 10% set is contained in the 25% set, and so on.
    """
    if fraction >= 1.0:
        return rows.reset_index(drop=True)
    info = rows.groupby(group_col)[label_col].agg(lambda s: s.value_counts().sort_index().idxmax()).to_frame("label")
    info["n"] = rows.groupby(group_col).size()
    rng = np.random.default_rng(seed)
    keep: list[str] = []
    for label in sorted(info["label"].unique()):
        g = info[info["label"] == label].sort_index()
        g = g.iloc[rng.permutation(len(g))]
        cum = g["n"].cumsum().to_numpy()
        k = int(np.argmin(np.abs(cum - fraction * cum[-1]))) + 1
        keep += g.index[:k].tolist()
    return rows[rows[group_col].isin(set(keep))].reset_index(drop=True)


@dataclass
class DataBundle:
    """Everything the trainer needs; ``info`` goes into the metrics JSON."""

    spec: TaskSpec
    train_ds: object
    val_ds: object
    train_loader: DataLoader
    val_loader: DataLoader
    train_eval_loader: DataLoader  # training rows, no augmentation, no sampler (gap table)
    val_rows: pd.DataFrame  # aligned with val_ds.basenames
    class_weights: object  # tensor from the training rows (applied only for class_weighted_ce)
    info: dict


def _counts(ds, spec: TaskSpec) -> dict[str, int]:
    return {c: int((ds.labels == i).sum()) for i, c in enumerate(spec.order)}


def build_data(cfg: dict, fold: int) -> DataBundle:
    """Datasets and loaders of one fold."""
    spec = task_spec(cfg)
    tc, seed, bs = cfg["train"], int(cfg["seed"]), int(cfg["train"]["batch_size"])
    nw = int(tc["num_workers"])
    train_rows_all, val_rows_all = fold_split(fold)
    train_rows = subsample_groups(train_rows_all, float(tc["train_fraction"]), spec.label_col, seed)
    tf, ef = train_transform(cfg), build_transform(cfg, train=False)
    if hasattr(tf, "set_random_seed"):
        tf.set_random_seed(seed)  # workers are reseeded by seed_worker; this covers num_workers = 0
    train_ds = spec.dataset_cls(train_rows, cfg, tf)
    val_ds = spec.dataset_cls(val_rows_all, cfg, ef)
    train_eval_ds = spec.dataset_cls(train_rows, cfg, ef)
    sampler = (
        weighted_sampler(train_ds.rows, list(spec.order), seed, spec.label_col)
        if tc["imbalance"] == "weighted_sampler"
        else None
    )
    # drop_last on training only: a last batch of 1 would break batch normalization
    train_loader = make_loader(train_ds, bs, shuffle=True, seed=seed, num_workers=nw, sampler=sampler, drop_last=True)
    val_loader = make_loader(val_ds, bs, shuffle=False, seed=seed, num_workers=nw)
    train_eval_loader = make_loader(
        train_eval_ds, bs, shuffle=False, seed=seed, num_workers=nw, persistent_workers=False
    )
    counts = class_counts(train_ds.rows, list(spec.order), spec.label_col)
    weights = class_weights(train_ds.rows, list(spec.order), spec.label_col)
    info = {
        "fold": int(fold),
        "train_fraction_requested": float(tc["train_fraction"]),
        "train_fraction_actual": len(train_rows) / len(train_rows_all),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_train_dropped_plane_noisy": len(train_rows) - len(train_ds),
        "n_val_dropped_plane_noisy": len(val_rows_all) - len(val_ds),
        "train_class_counts": {c: int(n) for c, n in zip(spec.order, counts)},
        "val_class_counts": _counts(val_ds, spec),
        "class_weights_from_training_rows": {c: float(w) for c, w in zip(spec.order, weights)},
        "steps_per_epoch": len(train_loader),
        "sampler_draw_weight_per_class": None
        if sampler is None
        else {c: 1.0 / float(n) for c, n in zip(spec.order, counts)},
    }
    val_rows = val_ds.rows.reset_index(drop=True)
    return DataBundle(spec, train_ds, val_ds, train_loader, val_loader, train_eval_loader, val_rows, weights, info)
