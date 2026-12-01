"""Per-image prediction tables (one schema for training-time validation and ``btmri.eval``).

Metrics must be recomputable from these files, so they keep raw logits, probabilities, the true label, the cluster used by the
bootstrap, the plane and the original resolution (the A12 shortcut variable).
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np
import pandas as pd

from btmri.data.resolution_reference import assign_bin, crop_side_px
from btmri.eval.calibration import apply_temperature
from btmri.utils.metrics_io import repo_path

RESOLUTION_REFERENCE = "reports/metrics/p2_resolution_reference.json"
_META_COLS = [
    "basename",
    "plane_code",
    "crop_x0",
    "crop_y0",
    "crop_x1",
    "crop_y1",
    "pad_top",
    "pad_bottom",
    "pad_left",
    "pad_right",
    "scale",
]


def sample_info(basenames: Sequence[str], cfg: dict) -> pd.DataFrame:
    """plane, original crop side and its dev-quartile scale bin for exactly these images (index = basename, same order)."""
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=_META_COLS)
    meta = meta[meta["basename"].isin(set(basenames))].set_index("basename").loc[list(basenames)]
    side = crop_side_px(meta, cfg["standardize"]["out_size"])
    edges = json.loads(repo_path(RESOLUTION_REFERENCE).read_text())["metrics"]["scale_bins"]["inner_edges_px"]
    return pd.DataFrame(
        {"plane": meta["plane_code"], "orig_crop_side_px": side, "orig_side_bin": assign_bin(side, edges)},
        index=meta.index,
    )


def predictions_frame(
    basenames: Sequence[str],
    y_true: np.ndarray,
    logits: np.ndarray,
    order: Sequence[str],
    cluster_col: str,
    clusters: Sequence[str],
    info: pd.DataFrame,
    temperature: float | None = None,
) -> pd.DataFrame:
    """``prob_*`` are T-scaled when a temperature is given (column ``temperature`` says which); logits are always raw."""
    probs = apply_temperature(logits, temperature)
    df = pd.DataFrame(
        {"image_id": list(basenames), "true_label": [order[i] for i in y_true], "true_idx": np.asarray(y_true, int)}
    )
    for i, c in enumerate(order):
        df[f"logit_{c}"] = np.asarray(logits)[:, i].astype(np.float32)
    for i, c in enumerate(order):
        df[f"prob_{c}"] = probs[:, i]
    df["pred_argmax"] = [order[i] for i in probs.argmax(1)]
    df["temperature"] = float(temperature) if temperature else 1.0
    df[cluster_col] = list(clusters)
    info = info.loc[list(basenames)]
    for col in info.columns:
        df[col] = info[col].to_numpy()
    return df


def arrays_from_frame(df: pd.DataFrame, order: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(true index, logits, probabilities) back from a prediction table."""
    return (
        df["true_idx"].to_numpy(int),
        df[[f"logit_{c}" for c in order]].to_numpy(np.float32),
        df[[f"prob_{c}" for c in order]].to_numpy(float),
    )
