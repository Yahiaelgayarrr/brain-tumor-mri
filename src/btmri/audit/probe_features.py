"""P1.6 shortcut probes — data side: feature sets, labels, thumbnails, grouped folds. (Brief item 6, exception E1.)

A *shortcut probe* asks: how well can the label be predicted from things that are NOT anatomy (file header, global
brightness, a 8x8 blur of the picture)? If a tiny classifier on those does well, a CNN could do well for the wrong reason.

Feature sets (the same three for both tasks):
  (a) file metadata only  - width, height, aspect, log10(file bytes), is_L, n_channels, JPEG n_tables, JPEG quantization
      means (luma / chroma; NaN on grayscale JPEGs), JPEG chroma subsampling (categorical).
  (b) (a) + global intensity summaries (mean, std, min, max, p1, p99, near-black share, brain share, Otsu threshold).
  (c) an 8x8 grayscale thumbnail (64 values in [0, 1]).
``jpeg_qt_hash`` is deliberately NOT a feature: it is an identifier of the encoder (a one-hot of it would just memorise
the encoder), while its numeric summaries are kept (Sub-Director local decision, P1.6).

Folds (E1): ``folds.csv`` does not exist before P2, so the probes use an in-script StratifiedGroupKFold(5, shuffle=True,
random_state=42) on official train minus the 4 train label-conflict images (D-018), stratified on the 4-class label and
grouped by ``dup_cluster_t1`` so a duplicate cluster never straddles train/validation. P2 re-runs the probes on D-018 folds.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from btmri.utils.metrics_io import repo_path

CLASSES = ("gl", "me", "pi", "no")  # fixed order = label ids 0..3
FILE_NUM = [
    "width",
    "height",
    "aspect",
    "log10_file_bytes",
    "is_L",
    "n_channels",
    "jpeg_n_qtables",
    "jpeg_qt_luma_mean",
    "jpeg_qt_chroma_mean",
]
FILE_CAT = ["jpeg_subsampling"]
INT_NUM = [
    "int_mean",
    "int_std",
    "int_min",
    "int_max",
    "int_p1",
    "int_p99",
    "near_black_frac",
    "brain_frac",
    "otsu_threshold",
]
THUMB_SIZE = 8
THUMB_COLS = [f"t{i:02d}" for i in range(THUMB_SIZE * THUMB_SIZE)]
FEATURE_SETS = ("a", "b", "c")
FEATURE_SET_NAMES = {"a": "(a) file metadata", "b": "(b) metadata + intensity", "c": "(c) 8x8 thumbnail"}
TASKS = ("binary", "4class")
EXCLUDED_FEATURES_NOTE = "jpeg_qt_hash excluded (identifier-like); its numeric summaries are kept"
THUMB_CACHE = "data/processed/thumb8.npy"


def thumbnail(path: str | Path, size: int = THUMB_SIZE) -> np.ndarray:
    """One image -> flat ``size*size`` float32 vector in [0, 1] (PIL grayscale, cv2 INTER_AREA = block average)."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"))
    return (cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).ravel()


def load_thumbnails(meta: pd.DataFrame, raw_dir: Path, cache: Path) -> np.ndarray:
    """(n, 64) thumbnails in metadata row order. Cached in ``thumb8.npy`` (git-ignored); the cache is rebuilt when its
    shape does not match or a recorded basename list differs, so a stale cache can never be used silently."""
    names_file = cache.with_suffix(".names.txt")
    names = "\n".join(meta["basename"].tolist())
    if cache.exists() and names_file.exists() and names_file.read_text() == names:
        arr = np.load(cache)
        if arr.shape == (len(meta), THUMB_SIZE * THUMB_SIZE):
            return arr
    arr = np.stack([thumbnail(raw_dir / p) for p in meta["rel_path"]]).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    names_file.write_text(names)
    return arr


def file_features(meta: pd.DataFrame) -> pd.DataFrame:
    """Feature set (a). Numeric columns are float; ``jpeg_subsampling`` is a string category ('NA' when absent)."""
    out = pd.DataFrame(index=meta.index)
    out["width"] = meta["width"].astype(float)
    out["height"] = meta["height"].astype(float)
    out["aspect"] = meta["aspect"].astype(float)
    out["log10_file_bytes"] = np.log10(meta["file_bytes"].astype(float))
    out["is_L"] = (meta["pil_mode"] == "L").astype(float)
    out["n_channels"] = meta["n_channels"].astype(float)
    out["jpeg_n_qtables"] = meta["jpeg_n_qtables"].astype("Float64").astype(float)
    out["jpeg_qt_luma_mean"] = meta["jpeg_qt_luma_mean"].astype(float)
    out["jpeg_qt_chroma_mean"] = meta["jpeg_qt_chroma_mean"].astype(float)  # NaN on grayscale JPEGs
    out["jpeg_subsampling"] = meta["jpeg_subsampling"].astype("Int64").astype(str).replace({"<NA>": "NA"})
    return out


def build_features(meta: pd.DataFrame, thumbs: np.ndarray) -> dict[str, pd.DataFrame]:
    """The three feature DataFrames, all indexed like ``meta``."""
    a = file_features(meta)
    b = pd.concat([a, meta[INT_NUM].astype(float)], axis=1)
    c = pd.DataFrame(thumbs, columns=THUMB_COLS, index=meta.index)
    return {"a": a, "b": b, "c": c}


def numeric_and_categorical(fs: str, X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Column groups for the ColumnTransformer: categorical = only ``jpeg_subsampling`` (sets a, b)."""
    cat = [c for c in FILE_CAT if c in X.columns]
    return [c for c in X.columns if c not in cat], cat


def labels(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Task labels from the filename class code (CLAUDE.md §5): 4-class ids per ``CLASSES``; binary 1 = tumor, 0 = no-tumor."""
    y4 = meta["class_code"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    assert not np.isnan(y4.astype(float)).any()
    return {"4class": y4.astype(int), "binary": (meta["class_code"] != "no").to_numpy().astype(int)}


def probe_splits(meta: pd.DataFrame, conflicts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of (training pool, official test) in ``meta``.

    Training pool = official train minus the 4 TRAIN label-conflict images (D-018). The 2 TEST conflict images stay in
    the official test (they are scored as released)."""
    bad = set(conflicts.loc[conflicts["split"] == "train", "basename"])
    is_train = (meta["split"] == "train").to_numpy()
    keep = is_train & ~meta["basename"].isin(bad).to_numpy()
    assert is_train.sum() - keep.sum() == len(bad) == 4, "expected exactly 4 train label-conflict images"
    return np.flatnonzero(keep), np.flatnonzero((meta["split"] == "test").to_numpy())


def grouped_folds(
    y4: np.ndarray, groups: np.ndarray, seed: int = 42, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """E1 folds: StratifiedGroupKFold(5, shuffle=True, random_state=42); y = 4-class label, groups = dup_cluster_t1.

    Returns positional (train_idx, val_idx) pairs into the arrays passed in. Asserts no group spans folds and that
    validation sets partition the data (every row validated exactly once)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(tr, va) for tr, va in sgkf.split(np.zeros(len(y4)), y4, groups)]
    assert_no_group_leak(folds, groups)
    return folds


def assert_no_group_leak(folds: list[tuple[np.ndarray, np.ndarray]], groups: np.ndarray) -> None:
    """L3: no duplicate cluster in both the training and the validation part of any fold; validation sets partition rows."""
    seen = np.zeros(len(groups), int)
    for tr, va in folds:
        assert not (set(groups[tr]) & set(groups[va])), "a duplicate cluster spans train/validation"
        seen[va] += 1
    assert (seen == 1).all(), "validation folds must partition the data"
