"""P6 coordinate mapping on synthetic images: odd and even sizes, off-centre crops. No model, no data file."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from btmri.inference.mapping import (bbox_of, heatmap_to_original, mask_to_original, points_to_original, points_to_processed)
from btmri.inference.preprocess import load_upload, preprocess_gray
from btmri.preprocessing.standardize import standardize_one
from btmri.utils.metrics_io import load_config, repo_path

PARAMS = load_config(repo_path("configs/preprocess.yaml"))["standardize"]
# (height, width): odd and even, wider and taller, smaller and much larger than 256
SHAPES = [(257, 311), (300, 256), (513, 401), (512, 512), (181, 215), (901, 1023), (1400, 1201)]


def synthetic(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """An off-centre bright "head" on black, and a small disc inside it as the mask."""
    gray = np.zeros((h, w), np.uint8)
    cv2.ellipse(gray, (int(w * 0.56), int(h * 0.45)), (int(w * 0.28), int(h * 0.36)), 0, 0, 360, 120, -1)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (int(w * 0.66), int(h * 0.37)), max(5, min(h, w) // 12), 1, -1)
    return gray, mask.astype(bool)


def processed_of(gray: np.ndarray):
    return preprocess_gray(load_upload(gray), PARAMS)


def centroid(mask: np.ndarray) -> np.ndarray:
    return np.argwhere(mask).mean(axis=0)


@pytest.mark.parametrize("shape", SHAPES)
def test_point_round_trip_within_one_pixel(shape):
    gray, _ = synthetic(*shape)
    geom = processed_of(gray)
    x0, y0, x1, y1 = geom.crop_box
    assert (x0, y0) != (0, 0) and abs((x0 + x1) - gray.shape[1]) > 1, "the crop should be off-centre"
    original = np.array([[x0, y0], [x1, y1], [(x0 + x1) / 2 + 0.3, y0 + 7.7], [x0 + 1.5, y1 - 2.25]], float)
    there_and_back = points_to_original(points_to_processed(original, geom), geom)
    assert np.abs(there_and_back - original).max() <= 1.0
    processed = np.array([[0.0, 0.0], [256.0, 256.0], [100.5, 37.25]])
    assert np.abs(points_to_processed(points_to_original(processed, geom), geom) - processed).max() <= 1.0
    # the crop box lands inside the 256 square, after the padding
    corners = points_to_processed(np.array([[x0, y0], [x1, y1]], float), geom)
    assert corners.min() >= -1e-9 and corners.max() <= 256 + 1e-9


@pytest.mark.parametrize("shape", SHAPES)
def test_mask_round_trip_centroid_within_one_pixel(shape):
    gray, mask = synthetic(*shape)
    geom = processed_of(gray)
    forward = standardize_one(gray, mask, PARAMS)                       # the P2 forward transform of a mask
    assert (forward["crop_x0"], forward["crop_y0"], forward["crop_x1"], forward["crop_y1"]) == geom.crop_box
    back = mask_to_original(forward["mask"] > 0, geom)
    assert back.shape == mask.shape and back.dtype == bool
    assert np.linalg.norm(centroid(back) - centroid(mask)) <= 1.0
    assert 2 * (back & mask).sum() / (back.sum() + mask.sum()) > 0.9


@pytest.mark.parametrize("shape", SHAPES)
def test_outputs_are_zero_outside_the_crop_box(shape):
    gray, _ = synthetic(*shape)
    geom = processed_of(gray)
    x0, y0, x1, y1 = geom.crop_box
    outside = np.ones(gray.shape, bool)
    outside[y0:y1, x0:x1] = False
    full_mask = mask_to_original(np.ones((256, 256), bool), geom)
    heat = heatmap_to_original(np.ones((256, 256), np.float32), geom)
    assert not full_mask[outside].any() and full_mask[y0:y1, x0:x1].all()
    assert heat.dtype == np.float32 and heat.shape == gray.shape
    assert (heat[outside] == 0).all() and np.allclose(heat[y0:y1, x0:x1], 1.0)


def test_heatmap_peak_lands_where_the_point_mapping_says():
    gray, _ = synthetic(513, 401)
    geom = processed_of(gray)
    heat = np.zeros((256, 256), np.float32)
    heat[98:103, 148:153] = 1.0                                          # centre of pixel (x=150, y=100)
    back = heatmap_to_original(heat, geom)
    rows, cols = np.nonzero(back >= back.max() - 1e-6)
    expected = points_to_original(np.array([[150.5, 100.5]]), geom)[0]   # continuous coordinates
    assert abs(cols.mean() + 0.5 - expected[0]) <= 1.0 and abs(rows.mean() + 0.5 - expected[1]) <= 1.0


def test_bbox_and_shape_check():
    mask = np.zeros((10, 20), bool)
    assert bbox_of(mask) is None
    mask[2:5, 7:12] = True
    assert bbox_of(mask) == [7, 2, 11, 4]                               # inclusive corners
    gray, _ = synthetic(300, 256)
    with pytest.raises(ValueError):
        mask_to_original(np.zeros((128, 128), bool), processed_of(gray))
