"""Run configs for training: inheritance, the shared data section, and ``--override key=value`` (D-017).

Why: the data / transform / augmentation settings were fixed in P2 (``configs/preprocess.yaml``). Training configs must not copy them
(two copies drift apart), so a run config is *merged*: ``base:`` (another run config) + ``data_config:`` (the P2 sections) + overrides.
The merged dict is what gets saved next to the weights and inside every JSON, so a run is fully described by one file.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

import yaml

from btmri.utils.metrics_io import load_config, repo_path

DATA_SECTIONS = ("seed", "paths", "standardize", "data")  # taken from the data config; everything else there is P2-only
TASKS = ("tumor4", "plane")
IMBALANCE = ("none", "class_weighted_ce", "weighted_sampler")
# D-010 / PHASE_3_BRIEF allowed ranges: values outside are reported (they need the Director), not silently accepted
RANGES = {
    "train.lr": (1e-4, 3e-4),
    "train.weight_decay": (1e-4, 1e-2),
    "model.dropout": (0.2, 0.4),
    "train.label_smoothing": (0.0, 0.1),
    "train.epochs": (1, 30),
}


def deep_merge(base: dict, top: dict) -> dict:
    """New dict: ``top`` wins; nested dicts are merged key by key."""
    out = deepcopy(base)
    for k, v in top.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else deepcopy(v)
    return out


def _load_chain(path: Path) -> dict:
    cfg = load_config(path) or {}
    base = cfg.pop("base", None)
    return deep_merge(_load_chain(path.parent / base), cfg) if base else cfg


def apply_override(cfg: dict, item: str) -> None:
    """Apply one ``a.b.c=value``. The key must already exist (a typo must fail, not create a new unused key)."""
    if "=" not in item:
        raise ValueError(f"override {item!r} is not key=value")
    key, raw = item.split("=", 1)
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        if not isinstance(node.get(p), dict):
            raise KeyError(f"override key {key!r}: no section {p!r}")
        node = node[p]
    if leaf not in node:
        raise KeyError(f"override key {key!r} does not exist in the config")
    old, new = node[leaf], yaml.safe_load(raw)
    if isinstance(old, bool) and not isinstance(new, bool):
        raise ValueError(f"{key} expects true/false, got {raw!r}")
    if isinstance(old, float) and not isinstance(new, bool):
        new = float(new)  # YAML reads "1e-4" as a string
    node[leaf] = new


def out_of_range(cfg: dict) -> list[str]:
    """Human-readable list of recipe values outside the pre-registered ranges."""
    bad = []
    for key, (lo, hi) in RANGES.items():
        a, b = key.split(".")
        v = cfg[a][b]
        if not lo <= float(v) <= hi:
            bad.append(f"{key}={v} outside [{lo}, {hi}]")
    return bad


def validate(cfg: dict) -> None:
    """Hard errors only (things that would make the run meaningless)."""
    if cfg["task"] not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    if cfg["train"]["imbalance"] not in IMBALANCE:
        raise ValueError(f"train.imbalance must be one of {IMBALANCE}")
    if cfg["train"]["input_size"] != cfg["standardize"]["out_size"]:
        raise ValueError(f"only the processed size {cfg['standardize']['out_size']} is supported as input_size")
    if not 0.0 < float(cfg["train"]["train_fraction"]) <= 1.0:
        raise ValueError("train.train_fraction must be in (0, 1]")
    if cfg["data"]["image_variant"] not in cfg["data"]["variants"]:
        raise ValueError("unknown data.image_variant")


SEG_LOSSES = ("dice_bce", "bce")
# D-013 / PHASE_4_BRIEF / D-010 (weight decay) allowed ranges for the U-Net recipe
SEG_RANGES = {
    "train.batch_size": (8, 16),
    "train.lr": (1e-4, 5e-4),
    "train.weight_decay": (1e-4, 1e-2),
    "train.max_epochs": (1, 60),
    "loss.bce_weight": (0.3, 0.7),
    "data.augment.downscale.p": (0.3, 0.5),
}


def seg_out_of_range(cfg: dict) -> list[str]:
    """Values of a segmentation config outside the pre-registered ranges."""
    bad = []
    for key, (lo, hi) in SEG_RANGES.items():
        v = cfg
        for part in key.split("."):
            v = v[part]
        if not lo <= float(v) <= hi:
            bad.append(f"{key}={v} outside [{lo}, {hi}]")
    return bad


def load_seg_config(path: str | Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Merged, validated segmentation run config (same inheritance and override rules as :func:`load_run_config`)."""
    run = _load_chain(repo_path(path))
    data_cfg = load_config(repo_path(run.pop("data_config")))
    cfg = deep_merge({k: data_cfg[k] for k in DATA_SECTIONS}, run)
    for item in overrides:
        apply_override(cfg, item)
    if cfg["task"] != "seg":
        raise ValueError("a segmentation config needs task: seg")
    if cfg["loss"]["name"] not in SEG_LOSSES:
        raise ValueError(f"loss.name must be one of {SEG_LOSSES}")
    if cfg["train"]["input_size"] != cfg["standardize"]["out_size"]:
        raise ValueError(f"only the processed size {cfg['standardize']['out_size']} is supported as input_size")
    if cfg["data"]["image_variant"] not in cfg["data"]["variants"]:
        raise ValueError("unknown data.image_variant")
    if float(cfg["eval"]["threshold"]) != 0.5:
        raise ValueError("eval.threshold is fixed at 0.5 (D-012)")
    return cfg


def load_run_config(path: str | Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Merged, validated run config (see module docstring)."""
    run = _load_chain(repo_path(path))
    data_cfg = load_config(repo_path(run.pop("data_config")))
    cfg = deep_merge({k: data_cfg[k] for k in DATA_SECTIONS}, run)
    for item in overrides:
        apply_override(cfg, item)
    validate(cfg)
    return cfg
