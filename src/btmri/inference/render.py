"""Pictures for the screen, drawn from a ``predict()`` result on the rotated original image. Display only: no result changes."""
from __future__ import annotations

from typing import Sequence

import matplotlib
import numpy as np
from PIL import Image, ImageDraw


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32)


def mask_overlay(gray: np.ndarray, mask: np.ndarray, bbox: Sequence[int] | None, color: Sequence[int], alpha: float,
                 box_color: Sequence[int]) -> np.ndarray:
    """The image with the mask tinted and the bounding box (both corners included) drawn around it."""
    out = _rgb(gray)
    on = np.asarray(mask) > 0
    out[on] = (1 - alpha) * out[on] + alpha * np.asarray(color, np.float32)
    picture = Image.fromarray(out.round().astype(np.uint8))
    if bbox is not None:
        width = max(1, round(max(gray.shape) / 256))
        x0, y0, x1, y1 = bbox
        ImageDraw.Draw(picture).rectangle([x0 - width, y0 - width, x1 + width, y1 + width], outline=tuple(box_color),
                                          width=width)
    return np.asarray(picture)


def cam_overlay(gray: np.ndarray, heat: np.ndarray, colormap: str, alpha: float) -> np.ndarray:
    """The Grad-CAM map (0..1) over the image; the stronger the attention, the stronger the colour."""
    heat = np.clip(np.asarray(heat, np.float32), 0.0, 1.0)
    colour = np.asarray(matplotlib.colormaps[colormap](heat), np.float32)[:, :, :3] * 255.0
    weight = alpha * heat[:, :, None]
    return ((1 - weight) * _rgb(gray) + weight * colour).round().astype(np.uint8)
