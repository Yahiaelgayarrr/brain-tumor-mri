"""Temperature scaling and threshold choice (D-011)."""
import json

import numpy as np
import pytest
from scipy.special import softmax

from btmri.eval import calibration as C


def _synthetic(t0: float = 2.0, n: int = 20_000, k: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Labels drawn from softmax(z); the "model" reports z * t0, i.e. it is overconfident by exactly T = t0."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, (n, k))
    p = softmax(z, axis=1)
    y = (rng.random((n, 1)) > p.cumsum(axis=1)).sum(axis=1).clip(0, k - 1)
    return z * t0, y


def test_temperature_recovers_true_value_and_keeps_argmax():
    logits, y = _synthetic()
    t = C.fit_temperature(logits, y)
    assert abs(t - 2.0) <= 0.15
    assert (C.apply_temperature(logits, t).argmax(1) == logits.argmax(1)).all()
    assert C.nll(logits, y, t) < C.nll(logits, y, 1.0)


def test_choose_threshold_toy():
    p = np.array([0.99, 0.9, 0.8, 0.7, 0.2, 0.1, 0.75, 0.3])
    tumor = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)
    r = C.choose_threshold(p, tumor, target=0.8)               # needs 4 of 5 tumors: highest such t is 0.7
    assert r["threshold"] == 0.7 and r["sensitivity"] == pytest.approx(0.8) and r["specificity"] == pytest.approx(2 / 3)
    r = C.choose_threshold(p, tumor, target=0.98)              # needs all 5
    assert r["threshold"] == 0.2 and r["sensitivity"] >= 0.98 and r["specificity"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        C.choose_threshold(p, np.zeros(8, bool))


def test_threshold_is_chosen_on_scaled_probabilities():
    logits, y = _synthetic(n=2000)
    r = C.threshold_from_logits(logits, y, no_idx=3, temperature=2.0, target=0.98)
    scaled = 1 - C.apply_temperature(logits, 2.0)[:, 3]
    assert r["threshold"] in scaled and r["sensitivity"] >= 0.98 and r["temperature"] == 2.0
    assert np.mean(scaled[y != 3] >= r["threshold"]) == pytest.approx(r["sensitivity"])


def test_load_calibration(tmp_path):
    assert C.load_calibration(tmp_path) == (None, None)
    (tmp_path / C.CALIBRATION_FILE).write_text(json.dumps({"temperature": 1.5}))
    assert C.load_calibration(tmp_path) == (1.5, None)
    (tmp_path / C.THRESHOLD_FILE).write_text(json.dumps({"threshold": 0.3, "temperature": 1.5}))
    assert C.load_calibration(tmp_path) == (1.5, 0.3)
    (tmp_path / C.THRESHOLD_FILE).write_text(json.dumps({"threshold": 0.3, "temperature": 1.0}))
    with pytest.raises(ValueError):                            # threshold chosen at another temperature
        C.load_calibration(tmp_path)
