"""PyTorch datasets for classification, segmentation and plane tasks (P2.6; D-003, D-004, D-013, D-014, D-019).

Design rules:
* **One row source.** Rows come from ``btmri.data.splits.load_folds()`` (dev set, D-018). Every constructor checks that all basenames are
  dev rows and raises ``PermissionError`` otherwise, unless ``final=True`` (the L5 gate used only by ``btmri.eval --final``). So a
  training script cannot read an internal-test or official image by accident (L1).
* **No metadata leaks to the model.** A sample is ``(tensor, label | mask, basename)``; crop box, scale, zeroed fraction, file size ...
  are never returned (they are the shortcut features of P1/P2).
* **Image variant is configuration** (``data.image_variant``): which processed PNG is read is a config switch, not a code change.
* Masks are binarized at 127 (CLAUDE.md §5). Empty masks for no-tumor images (D-013) are generated here in memory: our addition,
  never written to ``data/raw``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from btmri.data.splits import load_folds
from btmri.utils.metrics_io import repo_path

MASK_THRESHOLD = 127


def fold_split(k: int, folds: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, val) = dev rows with fold != k, dev rows with fold == k. No other row source exists."""
    folds = load_folds() if folds is None else folds
    if k not in set(folds["fold"].unique()):
        raise ValueError(f"fold {k} not in {sorted(folds['fold'].unique())}")
    return folds[folds["fold"] != k].reset_index(drop=True), folds[folds["fold"] == k].reset_index(drop=True)


def _check_rows(rows: pd.DataFrame, final: bool) -> None:
    """Refuse any basename outside the dev set unless ``final`` (L1/L5)."""
    if final:
        return
    stray = set(rows["basename"]) - set(load_folds()["basename"])
    if stray:
        raise PermissionError(
            f"{len(stray)} rows are not dev rows (e.g. {sorted(stray)[0]}); test sets need final=True via btmri.eval (L1/L5)"
        )


def _paths(rows: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Image / mask paths for exactly these basenames (metadata is filtered to them straight away)."""
    variant = cfg["data"]["image_variant"]
    col = cfg["data"]["variants"][variant]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", col, "mask_path"])
    meta = meta[meta["basename"].isin(set(rows["basename"]))].set_index("basename")
    out = rows[["basename"]].join(meta.rename(columns={col: "img"}), on="basename")
    if out["img"].isna().any():
        raise ValueError("rows without processed image path")
    return out.reset_index(drop=True)


def gray_to_3ch(gray: np.ndarray) -> np.ndarray:
    """uint8 HxW -> HxWx3 (one channel replicated, D-004), shared by the datasets and P6 inference."""
    return np.repeat(gray[:, :, None], 3, axis=2)


def read_gray3(path: str | Path) -> np.ndarray:
    """Grayscale PNG -> uint8 HxWx3 (one channel replicated, D-004)."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return gray_to_3ch(g)


class _Base(Dataset):
    """Shared plumbing: row filtering, path lookup, transform; ``labels`` (int array) is exposed for samplers."""

    def __init__(self, rows: pd.DataFrame, cfg: dict, transform, final: bool = False):
        _check_rows(rows, final)
        self.cfg, self.transform = cfg, transform
        self.rows = self._select(rows.reset_index(drop=True))
        self.paths = _paths(self.rows, cfg)
        self.basenames = self.rows["basename"].tolist()
        self.labels = np.array([self.class_index[c] for c in self.rows[self.label_col]], dtype=np.int64)

    def _select(self, rows: pd.DataFrame) -> pd.DataFrame:
        return rows

    def __len__(self) -> int:
        return len(self.rows)


class ClassificationDataset(_Base):
    """(image 3x256x256 float, class index in ``data.class_order`` [gl, me, pi, no], basename)."""

    label_col = "class_code"

    def __init__(self, rows: pd.DataFrame, cfg: dict, transform, final: bool = False):
        self.class_index = {c: i for i, c in enumerate(cfg["data"]["class_order"])}
        super().__init__(rows, cfg, transform, final)

    def __getitem__(self, i: int):
        img = self.transform(image=read_gray3(self.paths.at[i, "img"]))["image"]
        return img, int(self.labels[i]), self.basenames[i]


class PlaneDataset(_Base):
    """(image, plane index in ``data.plane_order`` [ax, co, sa], basename). Rows with ``plane_label_noisy`` are excluded (D-019):
    their duplicates carry different plane codes, so the label is unreliable."""

    label_col = "plane_code"

    def __init__(self, rows: pd.DataFrame, cfg: dict, transform, final: bool = False):
        self.class_index = {c: i for i, c in enumerate(cfg["data"]["plane_order"])}
        super().__init__(rows, cfg, transform, final)

    def _select(self, rows: pd.DataFrame) -> pd.DataFrame:
        return rows[~rows["plane_label_noisy"].astype(bool)].reset_index(drop=True)

    def __getitem__(self, i: int):
        img = self.transform(image=read_gray3(self.paths.at[i, "img"]))["image"]
        return img, int(self.labels[i]), self.basenames[i]


class SegmentationDataset(_Base):
    """(image, mask 1x256x256 float in {0,1}, basename). Tumor images with their processed masks; with ``include_empty`` the
    no-tumor images are added with an all-zero mask generated on the fly (D-013, our addition, not a BRISC label).
    ``labels`` holds the class index (so a sampler can balance tumor / no-tumor)."""

    label_col = "class_code"

    def __init__(self, rows: pd.DataFrame, cfg: dict, transform, include_empty: bool = False, final: bool = False):
        self.include_empty = include_empty
        self.class_index = {c: i for i, c in enumerate(cfg["data"]["class_order"])}
        super().__init__(rows, cfg, transform, final)

    def _select(self, rows: pd.DataFrame) -> pd.DataFrame:
        keep = rows["class_code"].ne("no") | self.include_empty
        return rows[keep].reset_index(drop=True)

    def __getitem__(self, i: int):
        img = read_gray3(self.paths.at[i, "img"])
        mp = self.paths.at[i, "mask_path"]
        if self.rows.at[i, "class_code"] == "no":
            mask = np.zeros(img.shape[:2], np.uint8)
        else:
            m = cv2.imread(str(repo_path(mp)), cv2.IMREAD_GRAYSCALE)
            mask = (m > MASK_THRESHOLD).astype(np.uint8)
        out = self.transform(image=img, mask=mask)
        return out["image"], out["mask"].unsqueeze(0).to(torch.float32), self.basenames[i]
