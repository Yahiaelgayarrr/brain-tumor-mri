"""Tests for the NCC / dihedral near-duplicate machinery (Brief: transformed copy >= 0.999, unrelated < 0.9)."""
import cv2
import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from btmri.audit.ncc import (INVERSE, TRANSFORMS, all_pairs, apply_np, apply_torch, best_transform, pair_scores,
                             vectorise)


def synth(seed: int, size: int = 256) -> np.ndarray:
    """Asymmetric image: smooth random blobs plus an off-centre ellipse (uint8)."""
    rng = np.random.default_rng(seed)
    img = gaussian_filter(rng.random((size, size)), 12)
    img = (img - img.min()) / (img.max() - img.min())
    yy, xx = np.mgrid[:size, :size]
    img[((yy - 0.3 * size) / (0.12 * size)) ** 2 + ((xx - 0.65 * size) / (0.2 * size)) ** 2 <= 1] += 0.8
    return (255 * img / img.max()).astype(np.uint8)


@pytest.mark.parametrize("name", TRANSFORMS[1:])
def test_transformed_copy_scores_high_and_transform_is_recovered(name):
    a = synth(1)
    b = apply_np(a, name)
    xa, oka = vectorise(a)
    xb, okb = vectorise(b)
    score, rec = best_transform(xa, xb)
    assert oka and okb and score >= 0.999
    assert rec == INVERSE[name]            # T(b) must give back a
    assert best_transform(xa, vectorise(a)[0]) == (pytest.approx(1.0, abs=1e-4), "id")


def test_unrelated_images_below_09():
    s, _ = best_transform(vectorise(synth(1))[0], vectorise(synth(2))[0])
    assert s < 0.9


def test_constant_image_flagged_no_nan():
    v, ok = vectorise(np.full((100, 80), 7, np.uint8))
    assert not ok and not np.isnan(v).any() and np.all(v == 0)
    X = np.stack([vectorise(synth(1))[0], v, vectorise(synth(1))[0]])
    valid = np.array([True, False, True])
    r = all_pairs(X, valid, np.array([True, True, False]), 0.9, chunk_rows=2, device=torch.device("cpu"))
    assert not np.isnan(r.nn_any).any()
    assert list(zip(r.pairs["idx_a"], r.pairs["idx_b"])) == [(0, 2)]      # constant image never pairs
    assert r.nn_any[1] < -1                                                # excluded image has no neighbour


def test_max_over_d4_is_symmetric():
    rng = np.random.default_rng(0)
    imgs = [vectorise(synth(int(s)))[0] for s in rng.integers(0, 1000, 20)]
    A = torch.from_numpy(np.stack(imgs[:10])); B = torch.from_numpy(np.stack(imgs[10:]))
    ab, _ = pair_scores(A, B); ba, _ = pair_scores(B, A)
    assert torch.allclose(ab, ba, atol=1e-5)


def test_resized_copy_scores_high():
    a = synth(3, 512)
    b = cv2.resize(a, (369, 369), interpolation=cv2.INTER_AREA)
    assert best_transform(vectorise(a)[0], vectorise(b)[0])[0] >= 0.99


def test_torch_and_numpy_transforms_agree():
    x = np.random.default_rng(0).random((5, 64, 64)).astype(np.float32)
    for t in TRANSFORMS:
        got = apply_torch(torch.from_numpy(x), t).numpy()
        assert np.array_equal(got, np.stack([apply_np(i, t) for i in x]))


def test_all_pairs_finds_flipped_copy_and_excludes_self():
    a = synth(1); b = apply_np(a, "flipH_rot90"); c = synth(5)
    X = np.stack([vectorise(i)[0] for i in (a, c, b)])
    r = all_pairs(X, np.ones(3, bool), np.array([True, True, False]), 0.9, chunk_rows=2, device=torch.device("cpu"))
    assert list(zip(r.pairs["idx_a"], r.pairs["idx_b"])) == [(0, 2)] and r.pairs["ncc"][0] > 0.999
    assert r.nn_any_idx[0] == 2 and r.nn_any_idx[2] == 0 and r.nn_train_idx[2] == 0
