"""Tests for metadata feature functions (CLAUDE.md §4: preprocessing/metric invariants on synthetic data)."""
import math

import numpy as np

from btmri.data.metadata import intensity_features, mask_features, rgb_features
from btmri.utils.code_hash import compute_code_hash


def _disk_image() -> np.ndarray:
    yy, xx = np.mgrid[:256, :256]
    img = np.zeros((256, 256), np.uint8)
    img[(yy - 128) ** 2 + (xx - 128) ** 2 <= 80 ** 2] = 120
    return img


def test_brain_frac_and_near_black_on_disk():
    f = intensity_features(_disk_image(), brain_threshold=20, open_kernel=5, near_black=10)
    expected = math.pi * 80 ** 2 / 256 ** 2
    assert abs(f["brain_frac"] - expected) < 0.02
    assert abs(f["near_black_frac"] - (1 - expected)) < 0.02
    assert f["int_min"] == 0 and f["int_max"] == 120


def test_mask_two_squares_components_area_centroid():
    m = np.zeros((100, 200), np.uint8)
    m[10:20, 10:20] = 255      # 10x10 square, centre (14.5, 14.5)
    m[60:80, 150:170] = 255    # 20x20 square, centre (159.5, 69.5)
    f = mask_features(m, 100, 200)
    assert f["mask_n_components"] == 2 and f["mask_area_px"] == 100 + 400
    cx = ((np.arange(10, 20).mean() * 100) + (np.arange(150, 170).mean() * 400)) / 500 / 200
    cy = ((np.arange(10, 20).mean() * 100) + (np.arange(60, 80).mean() * 400)) / 500 / 100
    assert abs(f["mask_centroid_x_norm"] - cx) < 1e-9 and abs(f["mask_centroid_y_norm"] - cy) < 1e-9
    assert f["mask_is_binary_raw"] and f["mask_size_matches_image"] and not f["mask_empty"]
    assert abs(f["mask_area_pct"] - 100 * 500 / 20000) < 1e-9


def test_mask_non_binary_and_size_mismatch_and_empty():
    m = np.zeros((10, 10), np.uint8)
    m[2:4, 2:4] = 200
    m[5, 5] = 100  # below 127: not foreground, but makes the mask non-binary
    f = mask_features(m, 12, 10)
    assert not f["mask_is_binary_raw"] and f["mask_n_unique_raw"] == 3
    assert f["mask_area_px"] == 4 and not f["mask_size_matches_image"]
    e = mask_features(np.zeros((10, 10), np.uint8), 10, 10)
    assert e["mask_empty"] and e["mask_n_components"] == 0 and math.isnan(e["mask_centroid_x_norm"])
    assert mask_features(np.where(m > 0, 1, 0).astype(np.uint8), 10, 10, binarize=0)["mask_is_binary_raw"]


def test_rgb_identical():
    g = np.random.default_rng(0).integers(0, 255, (16, 16), dtype=np.uint8)
    rgb = np.stack([g, g, g], -1)
    assert rgb_features(rgb) == (True, 0)
    rgb2 = rgb.copy()
    rgb2[0, 0, 1] += 7 if rgb2[0, 0, 1] < 200 else -7
    ident, diff = rgb_features(rgb2)
    assert not ident and diff == 7
    assert rgb_features(g) == (True, 0)


def test_code_hash_stable():
    assert compute_code_hash() == compute_code_hash()
    assert len(compute_code_hash()) == 64
