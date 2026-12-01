"""P1.4 unit tests: outlier limits, masked-cell RMSE, MCAR rate, IsolationForest fit rows (hand-computed tiny examples)."""

import numpy as np
import pandas as pd

from btmri.audit.imputation_demo import impute, masked_rmse, mcar_mask
from btmri.audit.outliers import fit_iforest, iqr_limits, outside, z_limits


def test_iqr_limits_hand_computed():
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0])
    # numpy linear quartiles: Q1 = 3.25, Q3 = 7.75, IQR = 4.5 -> fences 3.25-6.75 = -3.5 and 7.75+6.75 = 14.5
    lo, hi = iqr_limits(x)
    assert (lo, hi) == (-3.5, 14.5)
    assert outside(np.array([-4, 0, 14.5, 15]), lo, hi).tolist() == [True, False, False, True]


def test_z_limits_hand_computed():
    x = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])  # mean 5, population std 2
    lo, hi = z_limits(x)
    assert (lo, hi) == (-1.0, 11.0)
    assert outside(np.array([11.0, 11.1, -1.0, -1.1]), lo, hi).tolist() == [False, True, False, True]


def test_nan_is_never_flagged():
    assert not outside(np.array([np.nan]), 0, 1).any()


def test_masked_rmse_only_on_masked_cells():
    true = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    imputed = np.array(
        [[2.0, 10.0], [2.0, 23.0], [100.0, 30.0]]
    )  # cell (2,0) is wrong but NOT masked -> must be ignored
    mask = np.array([[True, False], [False, True], [False, False]])
    r = masked_rmse(true, imputed, mask)
    assert r[0] == 1.0 and r[1] == 3.0
    assert np.isnan(masked_rmse(true, imputed, np.zeros_like(mask))).all()


def test_mean_imputation_value_in_original_units():
    x = np.array([[1.0, 100.0], [2.0, 200.0], [3.0, 300.0], [np.nan, 400.0]])
    out = impute(x, "mean")
    assert np.isclose(out[3, 0], 2.0) and np.isclose(out[0, 1], 100.0)  # mean of 1,2,3; observed cells untouched


def test_mcar_rate_within_one_percent_on_10000_cells():
    for rate in (0.05, 0.10, 0.20):
        m = mcar_mask((1000, 10), rate, seed=42)
        assert m.size == 10_000 and abs(m.mean() - rate) <= 0.01
    assert (mcar_mask((100, 10), 0.1, 0) == mcar_mask((100, 10), 0.1, 0)).all()  # reproducible


def test_iforest_fitted_on_train_rows_only():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    df["split"] = ["train"] * 200 + ["test"] * 100
    pipe, fit_idx = fit_iforest(df, ["a", "b", "c"], df["split"].eq("train"))
    assert len(fit_idx) == 200 and set(fit_idx).isdisjoint(df.index[df["split"] == "test"])
    assert pipe[0].n_samples_seen_ == 200  # the scaler saw exactly the train rows
    assert abs((pipe.predict(df.loc[fit_idx, ["a", "b", "c"]].to_numpy()) == -1).mean() - 0.02) < 0.01  # ~2% on train
