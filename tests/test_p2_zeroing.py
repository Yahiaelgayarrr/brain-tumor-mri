"""P2.5b tests: background zeroing (D-004 amendment A9) and the probes re-run on the zeroed images (CLAUDE.md L1, L2, L5, L6)."""

import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from btmri.audit import features_p2 as F
from btmri.preprocessing import standardize as st
from btmri.preprocessing import zero_background as Z
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/preprocess.yaml")
ZB = CFG["standardize"]["zero_background"]
MDIR = repo_path(CFG["paths"]["metrics_dir"])
META_P = repo_path(CFG["paths"]["metadata_parquet"])
built = (
    META_P.exists() and "processed_z_path" in pd.read_parquet(META_P).columns and (MDIR / "p2_zeroing.json").exists()
)
real = pytest.mark.skipif(
    not built, reason="run `python -m btmri.preprocessing.zero_background --stage choose|apply` first"
)


# ------------------------------------------------------------------ synthetic
def _head(noise_seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(noise_seed)
    img = rng.integers(0, 6, (256, 256)).astype(np.uint8)  # source-like frame noise (3-5 grey levels)
    cv2.circle(img, (128, 128), 70, 140, -1)
    cv2.circle(img, (128, 128), 12, 0, -1)  # dark hole inside the head
    return img


def test_pixels_outside_dilated_head_become_zero_and_inside_is_unchanged():
    img, d = _head(), 10
    out = Z.zero_background(img, d, 20, 5)
    keep = Z.dilate(Z.head_mask(img, 20, 5), d)
    assert (out[~keep] == 0).all() and np.array_equal(out[keep], img[keep])
    assert (img[~keep] > 0).any(), "the test image must have frame noise that is removed"
    assert out[128, 128] == 0 and keep[128, 128]  # hole inside the head is kept (not touched)


def test_zeroing_is_idempotent_and_head_mask_is_unchanged():
    img = _head(1)
    once = Z.zero_background(img, 10, 20, 5)
    assert np.array_equal(Z.zero_background(once, 10, 20, 5), once)
    assert np.array_equal(Z.head_mask(once, 20, 5), Z.head_mask(img, 20, 5))  # features inside the brain cannot change


def test_image_without_head_is_left_unchanged_not_blanked():
    img = np.random.default_rng(0).integers(0, 6, (64, 64)).astype(np.uint8)  # nothing above threshold 20
    assert np.array_equal(Z.zero_background(img, 10, 20, 5), img) and Z.zeroed_frac(img, 10, 20, 5) == 0.0


def test_larger_dilation_zeroes_less():
    img = _head(2)
    assert [int((Z.zero_background(img, d, 20, 5) == 0).sum()) for d in (5, 10, 15)] == sorted(
        [int((Z.zero_background(img, d, 20, 5) == 0).sum()) for d in (5, 10, 15)], reverse=True
    )


def test_standardize_entry_point_applies_zeroing_behind_the_flag():
    raw = np.zeros((300, 400), np.uint8)
    rng = np.random.default_rng(3)
    raw += rng.integers(0, 5, raw.shape).astype(np.uint8)
    cv2.circle(raw, (200, 150), 90, 150, -1)
    p = dict(CFG["standardize"], out_images_rel="x", out_masks_rel="y")
    off = st.standardize_one(raw, None, dict(p, zero_background={"enabled": False, "dilation_px": 10}))
    on = st.standardize_one(raw, None, dict(p, zero_background={"enabled": True, "dilation_px": 10}))
    assert "image_z" not in off and np.array_equal(on["image"], off["image"])
    assert np.array_equal(on["image_z"], Z.zero_background(off["image"], 10, p["threshold"], p["morph_kernel"]))


def test_features_blockiness_is_identical_before_and_after_zeroing():
    img = _head(4)
    z = Z.zero_background(img, 10, 20, 5)
    brain = F.brain_mask(img, 20, 5)
    assert np.array_equal(brain, F.brain_mask(z, 20, 5))
    row = {"crop_x0": 3, "crop_y0": 5, "pad_left": 0, "pad_top": 0, "scale": 0.6}
    a, b = F.processed_blockiness(img, brain, row), F.processed_blockiness(z, brain, row)
    assert all(abs(a[k] - b[k]) <= 1e-6 for k in a)


def test_background_features_of_a_zeroed_image_are_constant_zero():
    img = _head(5)
    z = Z.zero_background(img, 10, 20, 5)
    f = F.background_features(z, F.dilate_mask(F.brain_mask(z, 20, 5), CFG["probes_p2"]["dilate_px"]))
    assert f["bg_zero_frac"] == 1.0 and f["bg_mean"] == 0.0 and f["bg_bin_3_5"] == 0.0


# ------------------------------------------------------------------ real data
def test_d_is_fixed_at_10_in_config_and_no_code_path_chooses_d_from_masks():
    """A12 item 5: d = 10 is a constant of the config; the old selection rule survives only as a report that nothing calls."""
    import inspect

    assert ZB["dilation_px"] == 10 == Z.FIXED_D and ZB["enabled"] is True
    assert not hasattr(Z, "choose_d"), "the selecting function was renamed rule_d_report (report only)"
    for fn in (
        Z.main,
        Z.apply_zeroing,
        Z.run_safety,
        Z.safety_by_role,
        Z.zero_background,
        Z.keep_region,
        st.standardize_one,
    ):
        body = inspect.getsource(fn)
        assert "rule_d_report" not in body and "scan_candidates" not in body and "candidate_table" not in body, (
            fn.__name__
        )
    main_src = inspect.getsource(Z.main)
    assert 'choices=["apply", "safety"]' in main_src and "choose" not in main_src  # no 'choose' stage any more
    assert 'z["dilation_px"] == FIXED_D' in main_src  # a different d in the config stops every stage
    assert "dilation_px" in inspect.getsource(st.standardize_one)  # the entry point reads d from the config only


@pytest.mark.data
@real
def test_safety_after_fixing_reports_zero_tumor_pixels_zeroed_per_role():
    rec = json.loads((MDIR / "p2_zeroing.json").read_text())["metrics"]
    sa = rec["safety_after_fixing"]
    assert sa["run_id"] == "P2-PRE-006" and sa["fixed_dilation_px"] == 10 and sa["pass"] is True
    assert set(sa["per_role"]) == {"dev", "internal_test", "official_test", "excluded", "dropped_duplicate"}
    for role, v in sa["per_role"].items():
        assert v["tumor_px_zeroed_written_images"] == 0 and v["tumor_px_outside_dilated_head"] == 0, role
    assert sum(v["n_masks_checked"] for v in sa["per_role"].values()) == 4793
    assert sa["total_tumor_px_zeroed"] == 0
    dev = pd.read_parquet(META_P, columns=["role", "mask_path"])
    assert sa["per_role"]["dev"]["n_masks_checked"] == int(((dev["role"] == "dev") & dev["mask_path"].notna()).sum())
    pdv = rec["protocol_deviation"]
    assert (
        {"what_happened", "decision", "impact"} <= set(pdv)
        and "train_00687_gl_co" in pdv["what_happened"]
        and "d = 10" in pdv["decision"]
    )


@pytest.mark.data
@real
def test_historical_selection_record_matches_fixed_d():
    rec = json.loads((MDIR / "p2_zeroing.json").read_text())["metrics"]
    d = rec["chosen_dilation_px"]
    assert d == ZB["dilation_px"] == 10 and "HISTORICAL" in rec["selection_status"]
    assert rec["table"][str(d)]["all_images"]["tumor_px_outside"] == 0
    assert rec["applied"]["tumor_px_zeroed_check_on_written_images"]["tumor_px_zeroed_total"] == 0


@pytest.mark.data
@real
def test_zero_tumor_pixels_zeroed_over_all_masks_on_the_written_images():
    meta = pd.read_parquet(META_P)
    assert len(meta) == 6000 and meta["processed_z_path"].notna().all()
    chk = Z.mask_loss_check(meta, CFG)
    assert chk["tumor_px_zeroed_total"] == 0 and chk["n_masks_checked"] == 4793


@pytest.mark.data
@real
def test_written_zeroed_images_equal_the_rule_applied_to_the_unzeroed_images_and_are_idempotent():
    meta = pd.read_parquet(META_P)
    root = repo_path("")
    for i in np.random.default_rng(42).choice(len(meta), 25, replace=False):
        a = cv2.imread(str(root / meta["processed_path"].iat[i]), cv2.IMREAD_GRAYSCALE)
        z = cv2.imread(str(root / meta["processed_z_path"].iat[i]), cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(
            z,
            Z.zero_background(
                a, ZB["dilation_px"], CFG["standardize"]["threshold"], CFG["standardize"]["morph_kernel"]
            ),
        )
        assert np.array_equal(Z.zero_background(z, ZB["dilation_px"]), z)
        assert meta["zeroed_px_frac"].iat[i] == pytest.approx(Z.zeroed_frac(a, ZB["dilation_px"]))


@pytest.mark.data
@real
def test_splits_groups_and_lists_are_unchanged():
    from btmri.preprocessing.split_groups_all import col_hash

    meta = pd.read_parquet(META_P)
    frozen = load_config("configs/splits.yaml")["ct_screen"]["frozen_group_hashes"]
    assert (
        col_hash(meta["split_group"]) == frozen["split_group"]
        and col_hash(meta["split_group_all"]) == frozen["split_group_all"]
    )
    sha = json.loads((MDIR / "p2_splits.json").read_text())["metrics"]["output_sha256"]
    for f, h in sha.items():
        assert hashlib.sha256((repo_path("data/processed") / f).read_bytes()).hexdigest() == h, f


@pytest.mark.data
@real
def test_no_internal_test_basename_in_zeroed_feature_or_prediction_tables():
    internal = set(pd.read_csv(repo_path("data/processed/internal_test.csv"))["basename"])
    ft = pd.read_parquet(repo_path(CFG["probes_p2"]["features_parquet_zeroed"]))
    assert set(ft["role"]) == {"dev", "official_test"} and not (set(ft["basename"]) & internal) and len(ft) == 4920
    pr = repo_path("reports/metrics") / CFG["probes_p2"]["cv_predictions_zeroed"]
    if pr.exists():
        d = pd.read_parquet(pr)
        assert not (set(d["basename"]) & internal) and d.groupby("config")["basename"].nunique().eq(3920).all()
    rec = json.loads((MDIR / "p2_probe_cv.json").read_text())["metrics"]
    if "zeroed" in rec:
        assert (
            rec["zeroed"]["design"]["internal_test_used"] is False
            and rec["zeroed"]["design"]["internal_test_rows_in_feature_table"] == 0
        )


@pytest.mark.data
@real
def test_zeroed_block_has_criterion_and_chance_sanity_rows():
    rec = json.loads((MDIR / "p2_probe_cv.json").read_text())["metrics"]
    if "zeroed" not in rec:
        pytest.skip("zeroed CV not run")
    c = rec["criterion_zeroed"]
    assert c["pass"] == (c["binary"]["pass"] and c["four_class"]["pass"]) and rec["zeroed"]["criterion"] == c
    z = rec["zeroed"]["configs"]
    assert z["ii_bg-binary-lr"]["mean"]["balanced_accuracy"] == pytest.approx(
        0.5
    )  # background carries nothing after zeroing
    assert z["i0-binary-lr"]["mean"]["balanced_accuracy"] == pytest.approx(0.5)
    for k, v in rec["zeroed"]["label_shuffle"]["configs"].items():
        assert abs(v["mean"] - v["chance"]) < 0.03, k


@pytest.mark.data
@real
def test_traces_json_reports_identical_blockiness_after_zeroing():
    t = json.loads((MDIR / "p2_jpeg_traces.json").read_text())["metrics"]
    if not t.get("zeroed_variant_dev"):
        pytest.skip("traces not rebuilt")
    assert max(t["zeroed_variant_dev"]["max_abs_diff_dev_all_rows"].values()) <= 1e-6
