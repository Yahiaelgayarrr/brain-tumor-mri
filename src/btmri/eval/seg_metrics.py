"""Segmentation metrics (D-012, D-013). Pure numpy / OpenCV: no model, no files, so every definition can be checked by hand.

Dice = how much two masks overlap, 2·|P∩G| / (|P| + |G|). IoU = |P∩G| / |P∪G|. Both look at tumor (foreground) pixels only,
because background is ~98% of an image and would hide every mistake.

Two kinds of image are scored differently, because Dice cannot be defined when there is no tumor:

* **tumor image**: Dice and IoU. An empty prediction scores 0 (a missed tumor is the worst case, it must not vanish from the mean).
* **no-tumor image**: Dice and IoU are NaN (undefined) and never enter a tumor mean. Instead we count false masks: any remaining
  component = false positive (FP); an empty prediction = true negative (TN).

Per-image values live in a table; every aggregate here is computed from that table alone, so it can be recomputed (or
bootstrapped) later from the saved parquet without running the model again.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import pandas as pd

CONNECTIVITY = 8  # diagonal neighbours belong to the same blob
TUMOR_CLASSES = ("gl", "me", "pi")
TERTILES = ("small", "medium", "large")
RECORD_FIELDS = (
    "pred_area",
    "n_components",
    "intersection",
    "union",
    "dice",
    "iou",
    "is_fp",
    "false_area_px",
    "false_area_pct_brain",
)


def _bool(mask: np.ndarray) -> np.ndarray:
    a = np.asarray(mask)
    if a.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {a.shape}")
    return a > 0


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Foreground Dice. NaN only when both masks are empty (nothing to overlap, so the score is undefined, not 1)."""
    p, g = _bool(pred), _bool(gt)
    total = int(p.sum()) + int(g.sum())
    return 2.0 * int((p & g).sum()) / total if total else float("nan")


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Foreground IoU (Jaccard). NaN only when both masks are empty."""
    p, g = _bool(pred), _bool(gt)
    union = int((p | g).sum())
    return int((p & g).sum()) / union if union else float("nan")


def _components(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(label image, area of each foreground component in label order 1..n)."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(_bool(mask).astype(np.uint8), connectivity=CONNECTIVITY)
    return labels, stats[1:, cv2.CC_STAT_AREA]


def count_components(mask: np.ndarray) -> int:
    return int(len(_components(mask)[1]))


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Keep components with area >= ``min_area`` (so 0 and 1 keep everything): drops speckles the network scatters."""
    m = _bool(mask)
    if min_area <= 1 or not m.any():
        return m.copy()
    labels, areas = _components(m)
    keep = np.concatenate([[False], areas >= min_area])  # label 0 is the background
    return keep[labels]


def per_image_record(pred: np.ndarray, gt: np.ndarray, is_tumor: bool, brain_area_px: float, min_area: int = 0) -> dict:
    """Everything one image contributes, after removing components smaller than ``min_area`` from the prediction.

    ``false_area_*`` is defined for no-tumor images only (there every predicted pixel is false); NaN on tumor images.
    ``false_area_pct_brain`` is the false area as a percentage of ``brain_area_px``.
    """
    p, g = remove_small_components(pred, min_area), _bool(gt)
    if p.shape != g.shape:
        raise ValueError(f"prediction {p.shape} and ground truth {g.shape} differ in shape")
    if not is_tumor and g.any():
        raise ValueError("a no-tumor image has a non-empty ground-truth mask")
    pred_area, n_comp = int(p.sum()), count_components(p)
    return {
        "gt_area": int(g.sum()),
        "pred_area": pred_area,
        "n_components": n_comp,
        "intersection": int((p & g).sum()),
        "union": int((p | g).sum()),
        "dice": dice(p, g) if is_tumor else float("nan"),
        "iou": iou(p, g) if is_tumor else float("nan"),
        "is_fp": bool(not is_tumor and n_comp > 0),
        "false_area_px": float("nan") if is_tumor else float(pred_area),
        "false_area_pct_brain": float("nan")
        if is_tumor or not brain_area_px
        else 100.0 * pred_area / float(brain_area_px),
    }


# ------------------------------------------------------------------ tumor-size tertiles (G8)
def tertile_cutpoints(train_tumor_areas: Sequence[float]) -> list[float]:
    """Two cut-points splitting the TRAINING tumor areas into thirds; fixed before any evaluation set is looked at."""
    return [float(v) for v in np.quantile(np.asarray(train_tumor_areas, float), [1 / 3, 2 / 3])]


def size_tertile(area: float, cutpoints: Sequence[float]) -> str:
    """small: area <= c1; medium: c1 < area <= c2; large: area > c2."""
    c1, c2 = cutpoints
    return TERTILES[0] if area <= c1 else TERTILES[1] if area <= c2 else TERTILES[2]


# ------------------------------------------------------------------ aggregates over the per-image table
def _spread(values: np.ndarray) -> dict:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "iqr": float("nan"),
        }
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {
        "mean": float(v.mean()),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def tumor_summary(d: pd.DataFrame, prefix: str = "") -> dict:
    """Dice / IoU distribution over the tumor rows of ``d`` (``prefix`` selects raw or post-processed columns)."""
    t = d[d["is_tumor"].astype(bool)]
    return {
        "n": int(len(t)),
        "dice": _spread(t[f"{prefix}dice"].to_numpy()),
        "iou": _spread(t[f"{prefix}iou"].to_numpy()),
        "n_empty_prediction": int((t[f"{prefix}pred_area"] == 0).sum()),
    }


def no_tumor_summary(d: pd.DataFrame, prefix: str = "") -> dict:
    """The healthy-brain question: how often is a mask drawn, and how big is it (over all such images, and over the FP ones only)."""
    h = d[~d["is_tumor"].astype(bool)]
    fp = h[h[f"{prefix}is_fp"].astype(bool)]

    def mean(frame: pd.DataFrame, col: str) -> float:
        return float(frame[f"{prefix}{col}"].mean()) if len(frame) else float("nan")

    return {
        "n": int(len(h)),
        "n_fp": int(len(fp)),
        "n_tn": int(len(h) - len(fp)),
        "fp_rate": float(len(fp) / len(h)) if len(h) else float("nan"),
        "mean_false_area_px_all": mean(h, "false_area_px"),
        "mean_false_area_pct_brain_all": mean(h, "false_area_pct_brain"),
        "mean_false_area_px_fp_only": mean(fp, "false_area_px"),
        "mean_false_area_pct_brain_fp_only": mean(fp, "false_area_pct_brain"),
    }


def weighted_miou(d: pd.DataFrame, prefix: str = "", classes: Sequence[str] = TUMOR_CLASSES) -> dict:
    """BRISC-comparable weighted mIoU in both readings (the paper does not say which it used, D-012).

    per class c, then averaged with weights = number of images of class c in the evaluated set:

    * ``per_image``: class value = mean of the per-image IoUs (a small tumor counts as much as a large one);
    * ``pooled_pixel``: class value = sum of intersections / sum of unions (large tumors dominate).
    """
    t = d[d["is_tumor"].astype(bool)]
    per_class, n_total, per_image, pooled = {}, 0, 0.0, 0.0
    for c in classes:
        sub = t[t["class_code"] == c]
        n = int(len(sub))
        a = float(sub[f"{prefix}iou"].mean()) if n else float("nan")
        union = float(sub[f"{prefix}union"].sum())
        b = float(sub[f"{prefix}intersection"].sum()) / union if union else float("nan")
        per_class[c] = {"n": n, "mean_per_image_iou": a, "pooled_pixel_iou": b}
        if n:
            n_total, per_image, pooled = n_total + n, per_image + n * a, pooled + n * b
    return {
        "per_image_weighted_miou": per_image / n_total if n_total else float("nan"),
        "pooled_pixel_weighted_miou": pooled / n_total if n_total else float("nan"),
        "weights": "tumor-class image counts of the evaluated set",
        "n_tumor": n_total,
        "per_class": per_class,
    }


def aggregate(d: pd.DataFrame, cutpoints: Sequence[float], prefix: str = "") -> dict:
    """The D-012 segmentation panel from the per-image table (columns: class_code, plane, is_tumor, gt_area + record fields)."""
    t = d[d["is_tumor"].astype(bool)]
    h = d[~d["is_tumor"].astype(bool)]
    bins = t["gt_area"].map(lambda a: size_tertile(a, cutpoints))
    return {
        "n_images": int(len(d)),
        "tumor": {
            "overall": tumor_summary(t, prefix),
            "per_class": {str(c): tumor_summary(s, prefix) for c, s in t.groupby("class_code")},
            "per_plane": {str(p): tumor_summary(s, prefix) for p, s in t.groupby("plane")},
            "per_size_tertile": {b: tumor_summary(t[bins == b], prefix) for b in TERTILES},
        },
        "size_tertile_cutpoints_px": [float(c) for c in cutpoints],
        "no_tumor": {
            "overall": no_tumor_summary(h, prefix),
            "per_plane": {str(p): no_tumor_summary(s, prefix) for p, s in h.groupby("plane")},
        },
        "brisc_weighted_miou": weighted_miou(d, prefix),
    }
