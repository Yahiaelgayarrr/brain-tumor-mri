"""P1.5 unit tests: 70/30 verdict, pooled pixel share, stratified sample, follow-up helpers (hand-computed tiny examples)."""

import numpy as np
import pandas as pd
import pytest

from btmri.audit.balance import imbalance_verdict, pixel_balance_metrics, pooled_pixel_share
from btmri.audit.outliers import flags_excluding_degenerate
from btmri.audit.visualize import stratified_sample


def test_verdict_two_class_imbalanced():
    v = imbalance_verdict([79, 21])
    assert v["verdict"] == "imbalanced" and v["max_share"] == pytest.approx(0.79)
    assert v["imbalance_ratio_max_over_min"] == pytest.approx(79 / 21)


def test_verdict_four_class_balanced_and_shares_sum_to_one():
    v = imbalance_verdict([23, 27, 29, 21])
    assert v["verdict"] == "balanced" and sum(v["shares"]) == pytest.approx(1.0)


def test_verdict_boundary_is_strict():
    assert imbalance_verdict([70, 30])["verdict"] == "balanced"  # exactly 70% is not "> 70%"
    assert imbalance_verdict([71, 29])["verdict"] == "imbalanced"


def test_pooled_pixel_share_is_pooled_not_mean_of_ratios():
    # image A: 10 of 100 px (10%); image B: 0 of 900 px -> pooled 10/1000 = 1%, mean of per-image shares would be 5%
    p = pooled_pixel_share([10, 0], [100, 900])
    assert p["foreground_share"] == pytest.approx(0.01) and p["background_share"] == pytest.approx(0.99)
    assert p["background_to_foreground"] == pytest.approx(99.0)


def test_pooled_pixel_share_tiny_masks():
    masks = [np.zeros((4, 4)), np.zeros((4, 4))]
    masks[0][:2, :2] = 1  # 4 fg px
    masks[1][0, 0] = 1  # 1 fg px
    p = pooled_pixel_share([m.sum() for m in masks], [m.size for m in masks])
    assert p["foreground_share"] == pytest.approx(5 / 32) and p["foreground_share"] + p[
        "background_share"
    ] == pytest.approx(1.0)


def test_pixel_balance_whole_dataset_counts_no_tumor_as_zero_foreground():
    df = pd.DataFrame(
        {
            "class_code": ["gl", "no", "gl", "no"],
            "split": ["train", "train", "test", "test"],
            "width": [10] * 4,
            "height": [10] * 4,
            "mask_area_px": [10.0, np.nan, 10.0, np.nan],
            "mask_area_pct": [10.0, np.nan, 10.0, np.nan],
            "brain_frac": [0.5] * 4,
        }
    )
    m, _ = pixel_balance_metrics(df)
    assert m["pooled_pixel_shares"]["all"]["tumor_images_only"]["foreground_share"] == pytest.approx(0.10)
    assert m["pooled_pixel_shares"]["all"]["whole_dataset"]["foreground_share"] == pytest.approx(0.05)
    assert m["per_class_stats"]["all"]["gl"]["tumor_frac_of_brain"]["mean"] == pytest.approx(0.2)  # 10 / (0.5 * 100)


def test_stratified_sample_exact_size_all_strata_present_and_reproducible():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"split": rng.choice(["train", "test"], 3000, p=[0.83, 0.17]), "class_code": rng.choice(list("abcd"), 3000)}
    )
    df.loc[:2, ["split", "class_code"]] = [["test", "d"]] * 3  # make sure a tiny stratum exists
    s = stratified_sample(df, 200, ["split", "class_code"], seed=42)
    assert len(s) == 200 and s.groupby(["split", "class_code"]).ngroups == df.groupby(["split", "class_code"]).ngroups
    assert s.index.equals(stratified_sample(df, 200, ["split", "class_code"], seed=42).index)


def test_flags_excluding_degenerate_drops_only_the_iqr_columns():
    df = pd.DataFrame({"split": ["train", "test"], "class_code": ["gl", "no"]})
    zf = pd.DataFrame({"a": [False, False], "w": [False, False]})
    qf = pd.DataFrame({"a": [False, False], "w": [True, True]})  # w is the degenerate feature: flagged everywhere
    out = flags_excluding_degenerate(df, zf, qf, pd.Series([False, True]), ["w"])
    assert out["iqr_any_feature_excluding_degenerate"]["train"]["n_flagged"] == 0
    assert out["flagged_by_ge2_methods_excluding_degenerate"]["test"]["n_flagged"] == 0  # only IF flags it now
