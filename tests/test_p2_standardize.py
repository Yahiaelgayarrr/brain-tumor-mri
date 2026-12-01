"""P2.2 tests: synthetic geometry of the D-004 crop, fallbacks, mask handling, coordinate round-trip, real-data invariants."""

from copy import deepcopy

import cv2
import numpy as np
import pandas as pd
import pytest

from btmri.preprocessing import standardize as st
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/preprocess.yaml")
P = CFG["standardize"]


def ellipse_image(h=300, w=600, cx=300, cy=150, ax=100, ay=80, val=150):
    img = np.zeros((h, w), np.uint8)
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, val, -1)
    return img


def test_box_matches_ellipse_within_margin():
    img = ellipse_image()
    box = st.brain_box(img, P["threshold"], P["morph_kernel"], P["crop_margin"])["box"]
    exp = (
        300 - 100 - P["crop_margin"],
        150 - 80 - P["crop_margin"],
        300 + 100 + P["crop_margin"],
        150 + 80 + P["crop_margin"],
    )
    assert all(abs(a - b) <= 2 for a, b in zip(box, exp))


def test_outputs_are_256_uint8_single_channel_and_mask_binary():
    img = ellipse_image()
    mask = np.zeros(img.shape, bool)
    mask[130:170, 280:320] = True
    r = st.standardize_one(img, mask, P)
    assert r["image"].shape == (256, 256) and r["image"].dtype == np.uint8
    assert r["mask"].shape == (256, 256) and set(np.unique(r["mask"])) <= {0, 255}
    assert not r["fallback"] and r["mask_px_outside_crop"] == 0 and r["mask_px_processed"] > 0


def test_tumor_at_edge_triggers_mask_outside_crop_fallback():
    img = ellipse_image()
    mask = np.zeros(img.shape, bool)
    mask[10:30, 10:30] = True  # far outside the brain box (the "app has no mask" case)
    r = st.standardize_one(img, mask, P)
    assert r["fallback"] and r["fallback_reason"] == "mask_outside_crop"
    assert (r["crop_x0"], r["crop_y0"], r["crop_x1"], r["crop_y1"]) == (0, 0, 600, 300)
    assert r["mask_px_outside_crop"] == 0 and r["mask_px_processed"] > 0


def test_tiny_contour_triggers_small_contour_fallback():
    img = ellipse_image(ax=12, ay=10)  # area ~ 377 px << 5% of 180,000
    r = st.standardize_one(img, None, P)
    assert r["fallback"] and r["fallback_reason"] == "small_contour"
    assert r["mask"] is None and r["image"].shape == (256, 256)


def test_pad_is_centred_and_square():
    pad = st.pad_square(100, 300)
    assert pad == {"side": 300, "pad_top": 100, "pad_bottom": 100, "pad_left": 0, "pad_right": 0}
    assert st.pad_square(5, 8)["pad_top"] + st.pad_square(5, 8)["pad_bottom"] == 3


def test_interpolation_rule():
    big, small = np.ones((512, 512), np.uint8), np.ones((100, 100), np.uint8)
    assert st.crop_pad_resize(big, (0, 0, 512, 512), st.pad_square(512, 512), 256)[1] == "area"
    assert st.crop_pad_resize(small, (0, 0, 100, 100), st.pad_square(100, 100), 256)[1] == "linear"
    assert (
        st.crop_pad_resize(np.ones((256, 256), np.uint8), (0, 0, 256, 256), st.pad_square(256, 256), 256)[1] == "none"
    )


def test_to_original_coords_roundtrip_mask_and_points():
    img = ellipse_image(h=300, w=500, cx=250, cy=150)
    m8 = np.zeros(img.shape, np.uint8)
    cv2.ellipse(m8, (240, 145), (50, 35), 0, 0, 360, 1, -1)
    mask = m8.astype(bool)
    r = st.standardize_one(img, mask, P)
    back = st.to_original_coords(r, mask=(r["mask"] > 0), orig_hw=img.shape)
    inter, union = (back & mask).sum(), (back | mask).sum()
    assert inter / union >= 0.95
    # a processed-pixel centre maps to the original pixel centre (continuous coords, pixel i spans [i, i+1))
    xy = st.to_original_coords(r, xy=np.array([[0.0, 0.0], [256.0, 256.0]]))
    assert xy[0, 0] == pytest.approx(r["crop_x0"] - r["pad_left"]) and xy[1, 1] == pytest.approx(
        256 / r["scale"] - r["pad_top"] + r["crop_y0"]
    )


def test_dice_iou_hand_computed():
    a = np.zeros((4, 4), bool)
    b = a.copy()
    a[0, :2] = True
    b[0, 1:3] = True  # |a|=2 |b|=2 inter=1 union=3
    d, i = st.dice_iou(a, b)
    assert d == pytest.approx(0.5) and i == pytest.approx(1 / 3)


# ---------------------------------------------------------------- real-data invariants
META = repo_path(CFG["paths"]["metadata_parquet"])
built = META.exists() and "mask_px_outside_crop" in pd.read_parquet(META).columns
real = pytest.mark.skipif(not built, reason="run `make preprocess` first")


@pytest.mark.data
@real
def test_real_data_invariants():
    m = pd.read_parquet(META)
    assert list(m.columns[59 : 59 + len(st.NEW_COLS)]) == st.NEW_COLS
    assert int(m["mask_px_outside_crop"].sum()) == 0
    tum = m[m["class_code"] != "no"]
    assert len(tum) == 4793 and (tum["mask_px_processed"] > 0).all() and tum["mask_path"].notna().all()
    assert m.loc[m["class_code"] == "no", "mask_path"].isna().all()
    assert len(m) == 6000 and all((repo_path("") / p).exists() for p in m["processed_path"])
    assert all((repo_path("") / p).exists() for p in tum["mask_path"])
    assert m["fallback_reason"].isin(["small_contour", "mask_outside_crop"]).sum() == m["fallback"].sum()


@pytest.mark.data
@real
def test_real_pngs_are_single_channel_256():
    m = pd.read_parquet(META).sample(30, random_state=0)
    for r in m.itertuples():
        a = cv2.imread(str(repo_path("") / r.processed_path), cv2.IMREAD_UNCHANGED)
        assert a.shape == (256, 256) and a.dtype == np.uint8
        if isinstance(r.mask_path, str):
            mk = cv2.imread(str(repo_path("") / r.mask_path), cv2.IMREAD_UNCHANGED)
            assert mk.shape == (256, 256) and set(np.unique(mk)) <= {0, 255}


@pytest.mark.data
@real
def test_idempotent_png_bytes_on_sample(tmp_path):
    """Re-run a seeded sample into tmp_path and compare with data/processed (P7.2: a test never writes there)."""
    m = pd.read_parquet(META)[lambda d: d.columns[:59]]
    sub = sorted(
        np.random.default_rng(CFG["seed"])
        .choice(len(m), CFG["standardize"]["idempotence_sample"], replace=False)
        .tolist()
    )
    cfg = deepcopy(CFG)
    s = cfg["standardize"]
    s["out_images"], s["out_masks"] = str(tmp_path / "images"), str(tmp_path / "masks")
    s["zero_background"]["out_images"] = str(tmp_path / "images_z")
    real = CFG["standardize"]
    pairs = [
        (tmp_path / "images", real["out_images"]),
        (tmp_path / "masks", real["out_masks"]),
        (tmp_path / "images_z", real["zero_background"]["out_images"]),
    ]
    for task in st.tasks(m, cfg, sub):
        st._work(task)
        for new_dir, old_dir in pairs:
            name = f"{task[3]}.png"
            if task[2] is None and new_dir.name == "masks":
                continue
            assert (new_dir / name).read_bytes() == (repo_path(old_dir) / name).read_bytes(), (old_dir, name)
