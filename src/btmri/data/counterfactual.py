"""A12 resolution counterfactual in RAW space (D-004 A12 item 3, D-012 A12). Inference only; deterministic; nothing is fitted.

A12 says: "downscale each crop to the no-tumor median ORIGINAL crop size, upsample back, re-predict". The crop meant is the crop in the
original image (before the pipeline shrank it to 256), so the operation must start from the RAW file: crop box + zero pad (stored in
the metadata) -> shrink the padded square to ``target_side`` px (INTER_AREA) -> [A2 only: JPEG round trip, which adds the 8-px block
trace a smaller JPEG source would have] -> resize to 256 with the pipeline's own rule -> the same background zeroing (d = 10). The
result is "this image as if it had been acquired at ``target_side`` px", as the 256 px network input.

The processed-space helper of P2.6b (``transforms.resolution_perturbation_processed``) is NOT this: with target 344 >= 256 it is an identity.
Works for any metadata row (dev, internal-test, official); the caller is responsible for the L1/L5 gate (P3 calls it under ``--final``).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd

from btmri.preprocessing.standardize import crop_pad_resize, load_gray
from btmri.preprocessing.zero_background import zero_background
from btmri.utils.metrics_io import load_config, repo_path


class Counterfactual(NamedTuple):
    """``image``: uint8 256x256 (zeroed); ``identity``: True when the crop was already <= target and the standard zeroed image is returned."""

    image: np.ndarray
    identity: bool


def padded_side(row: pd.Series | dict) -> int:
    """Side (px) of the zero-padded square crop before it was resized to 256 (stored crop box + pad)."""
    return int(row["crop_x1"] - row["crop_x0"] + row["pad_left"] + row["pad_right"])


def render_from_raw(
    row: pd.Series | dict, target_side: int, jpeg_quality: int | None = None, cfg: dict | None = None
) -> np.ndarray:
    """Always-computing core (no identity shortcut): raw -> crop+pad -> [shrink to target if larger] -> [JPEG] -> 256 -> zeroing.

    Kept separate so the consistency test can run the full path with ``target_side`` = the image's own side (must equal the stored image).
    JPEG is applied only when the crop was actually shrunk (a crop at or below the target is not re-simulated).
    """
    cfg = load_config("configs/preprocess.yaml") if cfg is None else cfg
    s = cfg["standardize"]
    gray = load_gray(
        Path(repo_path(cfg["paths"]["raw_dir"])) / row["rel_path"]
    )  # same grayscale conversion as the pipeline
    box = (int(row["crop_x0"]), int(row["crop_y0"]), int(row["crop_x1"]), int(row["crop_y1"]))
    pad = {k: int(row[k]) for k in ("pad_top", "pad_bottom", "pad_left", "pad_right")}
    side = box[2] - box[0] + pad["pad_left"] + pad["pad_right"]
    pad["side"] = side
    c = cv2.copyMakeBorder(
        gray[box[1] : box[3], box[0] : box[2]],
        pad["pad_top"],
        pad["pad_bottom"],
        pad["pad_left"],
        pad["pad_right"],
        cv2.BORDER_CONSTANT,
        value=0,
    )
    if side > target_side:
        c = cv2.resize(c, (target_side, target_side), interpolation=cv2.INTER_AREA)
        if jpeg_quality is not None:
            ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            assert ok
            c = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    n = c.shape[0]
    out_size = int(s["out_size"])
    if n != out_size:  # the pipeline's rule: AREA when shrinking, LINEAR when enlarging
        c = cv2.resize(c, (out_size, out_size), interpolation=cv2.INTER_AREA if n > out_size else cv2.INTER_LINEAR)
    return zero_background(c, int(s["zero_background"]["dilation_px"]), s["threshold"], s["morph_kernel"])


def resolution_counterfactual_from_raw(
    row: pd.Series | dict, target_side: int, jpeg_quality: int | None = None, cfg: dict | None = None
) -> Counterfactual:
    """The A12 counterfactual of one image (variant A1: ``jpeg_quality=None``; A2: e.g. 90). See the module docstring.

    If the padded crop side is <= ``target_side`` the image already is at or below the target: the standard processed zeroed image is
    returned with ``identity=True`` (those images carry no counterfactual and are reported separately).
    """
    cfg = load_config("configs/preprocess.yaml") if cfg is None else cfg
    if padded_side(row) <= target_side:
        img = cv2.imread(str(repo_path(row["processed_z_path"])), cv2.IMREAD_GRAYSCALE)
        assert img is not None
        return Counterfactual(img, True)
    return Counterfactual(render_from_raw(row, target_side, jpeg_quality, cfg), False)
