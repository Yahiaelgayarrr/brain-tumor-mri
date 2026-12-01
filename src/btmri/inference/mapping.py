"""Processed (256x256) <-> original image coordinates.

The forward transform is: crop to ``crop_box`` -> zero-pad to a square of ``square_side`` -> resize to 256. So, in continuous
coordinates where pixel i spans [i, i+1):  processed = (original - crop_origin + pad) * scale,  with scale = 256 / square_side.
Everything here takes a :class:`btmri.inference.preprocess.Processed` (only its geometry fields are read).

Why the mask inverse is not a plain ``cv2.resize``: P2 downsized masks with OpenCV's nearest neighbour, which makes processed pixel i
copy the crop pixel floor(i * f), f = square_side / 256 (the pixel's top-left corner, not its centre). The segmenter learned from
masks made that way. Resizing back with plain nearest neighbour applies the same rule a second time and shifts the mask down and
right by about 2 px. Giving each original pixel j the processed pixel whose sample point is closest, i = round(j / f), undoes that;
``p6_parity.json`` reports both errors on the validation masks.
"""

from __future__ import annotations

import cv2
import numpy as np

from btmri.inference.preprocess import Processed
from btmri.preprocessing.standardize import to_original_coords

OUT_SIZE = 256


def geometry_row(geom: Processed) -> dict:
    """The geometry under the P2 metadata column names (the form ``to_original_coords`` takes)."""
    x0, y0, x1, y1 = geom.crop_box
    return {
        "crop_x0": x0,
        "crop_y0": y0,
        "crop_x1": x1,
        "crop_y1": y1,
        "scale": geom.scale,
        **{f"pad_{k}": v for k, v in geom.pad.items()},
    }


def points_to_original(xy: np.ndarray, geom: Processed) -> np.ndarray:
    """(N, 2) processed (x, y) -> (N, 2) original (x, y), continuous coordinates (the P2 function)."""
    return to_original_coords(geometry_row(geom), xy=np.asarray(xy, float).reshape(-1, 2))


def points_to_processed(xy: np.ndarray, geom: Processed) -> np.ndarray:
    """(N, 2) original (x, y) -> (N, 2) processed (x, y): the exact algebraic inverse of :func:`points_to_original`."""
    a = np.asarray(xy, float).reshape(-1, 2)
    x0, y0 = geom.crop_box[0], geom.crop_box[1]
    return np.stack(
        [(a[:, 0] - x0 + geom.pad["left"]) * geom.scale, (a[:, 1] - y0 + geom.pad["top"]) * geom.scale], axis=1
    )


def _paste(square: np.ndarray, geom: Processed) -> np.ndarray:
    """Cut the padding off a square_side x square_side array and place it at the crop box; zero everywhere else."""
    x0, y0, x1, y1 = geom.crop_box
    top, left = geom.pad["top"], geom.pad["left"]
    full = np.zeros(geom.original_shape, dtype=square.dtype)
    full[y0:y1, x0:x1] = square[top : top + (y1 - y0), left : left + (x1 - x0)]
    return full


def _check(arr: np.ndarray) -> None:
    if arr.shape != (OUT_SIZE, OUT_SIZE):
        raise ValueError(f"expected a {OUT_SIZE}x{OUT_SIZE} array, got {arr.shape}")


def mask_to_original(mask: np.ndarray, geom: Processed) -> np.ndarray:
    """256x256 mask -> bool mask of the original image's size (nearest neighbour; False outside the crop box)."""
    _check(mask)
    factor = geom.square_side / OUT_SIZE
    index = np.clip(np.floor(np.arange(geom.square_side) / factor + 0.5).astype(int), 0, OUT_SIZE - 1)
    return _paste(np.asarray(mask, bool)[np.ix_(index, index)], geom)


def heatmap_to_original(heat: np.ndarray, geom: Processed) -> np.ndarray:
    """256x256 float map -> float32 map of the original image's size (bilinear; 0 outside the crop box).

    Bilinear with pixel centres aligned, the same convention as the image resize: a heat map is smooth and has no label sampling.
    """
    _check(heat)
    square = cv2.resize(
        np.asarray(heat, np.float32), (geom.square_side, geom.square_side), interpolation=cv2.INTER_LINEAR
    )
    return _paste(square, geom)


def bbox_of(mask: np.ndarray) -> list[int] | None:
    """[x0, y0, x1, y1] of the True pixels, x1/y1 INCLUSIVE (the btmri.location convention); None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
