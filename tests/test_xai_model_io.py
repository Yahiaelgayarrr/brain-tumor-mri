"""Identity check and validation-only guard of btmri.xai.model_io, on temporary fixtures. No project data or model is read."""

import cv2
import numpy as np
import pandas as pd
import pytest

from btmri.eval.calibration import apply_temperature
from btmri.eval.metrics import decide_threshold
from btmri.xai import model_io

ORDER = ["gl", "me", "pi", "no"]
T = 0.8


def _saved(names, logits):
    plain = pd.DataFrame({"image_id": names, **{f"logit_{c}": logits[:, i] for i, c in enumerate(ORDER)}})
    probs = apply_temperature(logits, T)
    a15 = pd.DataFrame(
        {
            "image_id": names,
            **{f"prob_{c}": probs[:, i] for i, c in enumerate(ORDER)},
            "pred_threshold": np.array(ORDER)[decide_threshold(probs, 0.5, 3)],
        }
    )
    return plain, a15


def test_identity_check_passes_on_equal_outputs_and_stops_on_a_difference():
    names = ["a", "b", "c"]
    logits = np.array([[2, 0, 0, 0], [0, 0, 0, 3], [0, 1, 0.5, 0]], np.float32)
    plain, a15 = _saved(names, logits)
    out = model_io.identity_check(
        names, logits, plain.iloc[::-1], a15, T, 0.5, ORDER, 1e-4
    )  # row order does not matter
    assert out["max_abs_dp_vs_saved_logits"] < 1e-12 and out["n_decisions_differ"] == 0
    moved = logits.copy()
    moved[0, 0] += 0.1
    with pytest.raises(RuntimeError, match="identity check failed"):
        model_io.identity_check(names, moved, plain, a15, T, 0.5, ORDER, 1e-4)
    with pytest.raises(RuntimeError, match="same set"):
        model_io.identity_check(names[:2], logits[:2], plain, a15, T, 0.5, ORDER, 1e-4)


def test_val_only_guard_refuses_test_files_and_foreign_images(tmp_path):
    ok, other, secret = tmp_path / "ok.png", tmp_path / "other.png", tmp_path / "x_internal_test.parquet"
    for p in (ok, other):
        cv2.imwrite(str(p), np.zeros((4, 4), np.uint8))
    secret.write_text("x")
    original = cv2.imread
    with model_io.val_only_guard([ok], roots=[tmp_path]):
        assert cv2.imread(str(ok), cv2.IMREAD_GRAYSCALE).shape == (4, 4)
        with pytest.raises(PermissionError):
            cv2.imread(str(other))
        with pytest.raises(PermissionError):
            open(secret)
        with pytest.raises(PermissionError):
            pd.read_parquet(secret)
    assert cv2.imread is original and secret.read_text() == "x"  # everything is restored afterwards
