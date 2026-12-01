"""R4 comparison functions: exact, within tolerance, beyond tolerance, misaligned IDs (tiny hand-made examples)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btmri.eval import gate
from btmri.report import repro_weights as rw


def table(shift: float = 0.0, ids=("a", "b"), pred=("gl", "no")) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": list(ids),
            "logit_gl": [2.0, 0.0],
            "prob_gl": [0.9 - shift, 0.1 + shift],
            "prob_no": [0.1 + shift, 0.9 - shift],
            "pred_argmax": list(pred),
            "pred_threshold": list(pred),
            "cf_identity": [np.nan, 1.0],
        }
    )


def judge(new: pd.DataFrame) -> tuple[str, dict]:
    summary = rw.classifier_summary(rw.compare_tables(table(), new))
    return rw.verdict_probs(summary), summary


@pytest.mark.parametrize("shift, verdict", [(0.0, rw.EXACT), (5e-5, rw.BF16), (2e-4, rw.FAIL)])
def test_probability_verdicts(shift, verdict):
    got, summary = judge(table(shift))
    assert got == verdict
    assert summary["max_abs_dp"] == pytest.approx(shift, abs=1e-12)
    assert summary["n_argmax_equal"] == summary["n_a15_equal"] == 2


def test_a_changed_decision_fails_even_with_equal_probabilities():
    got, summary = judge(table(pred=("gl", "gl")))
    assert got == rw.FAIL and summary["n_a15_equal"] == 1


@pytest.mark.parametrize("ids", [("b", "a"), ("a", "c")])
def test_misaligned_ids_are_an_error(ids):
    with pytest.raises(rw.Mismatch):
        rw.compare_tables(table(), table(ids=ids))


def test_missing_column_and_nan_pattern_are_errors():
    with pytest.raises(rw.Mismatch):
        rw.compare_tables(table(), table().drop(columns="prob_no"))
    with pytest.raises(rw.Mismatch):
        rw.compare_tables(table(), table().assign(cf_identity=[0.0, 1.0]))


def mask(n_on: int) -> np.ndarray:
    m = np.zeros((50, 50), bool)
    m.ravel()[:n_on] = True
    return m


@pytest.mark.parametrize("n_new, verdict", [(2000, rw.EXACT), (1999, rw.BF16), (1900, rw.FAIL)])
def test_mask_verdicts(n_new, verdict):
    cmp = rw.compare_masks({"a": mask(2000), "empty": mask(0)}, {"a": mask(n_new), "empty": mask(0)})
    assert cmp["min_dice_new_vs_saved"] == pytest.approx(2 * n_new / (2000 + n_new))
    columns = {"n_differ_per_column": {"plane": 0}, "max_abs_diff_per_column": {"dice": 0.0}}
    assert rw.verdict_masks([cmp], columns) == verdict


def test_identical_masks_with_different_columns_fail_and_misaligned_masks_error():
    cmp = rw.compare_masks({"a": mask(4)}, {"a": mask(4)})
    assert rw.verdict_masks([cmp], {"n_differ_per_column": {}, "max_abs_diff_per_column": {"dice": 0.1}}) == rw.FAIL
    with pytest.raises(rw.Mismatch):
        rw.compare_masks({"a": mask(4)}, {"b": mask(4)})


@pytest.mark.parametrize("shift, verdict", [(0.0, rw.EXACT), (5e-7, rw.EXACT), (5e-5, rw.FAIL)])
def test_cam_verdicts(shift, verdict):
    saved = np.zeros((3, 2, 2))
    new = saved.copy()
    new[1, 0, 0] = shift
    cmp = rw.compare_maps(saved, new)
    assert cmp["n_identical"] == (3 if shift == 0 else 2) and cmp["max_abs_diff"] == shift
    assert rw.verdict_maps({"layer4_low": cmp}) == verdict


def test_job_list_is_val_first_then_13_test_rows():
    assert all(split.startswith("val") for _, split, _ in rw.val_jobs())
    pairs = [(s, split) for s, split, _ in rw.test_jobs()]
    assert len(pairs) == len(set(pairs)) == 13
    assert {split for s, split in pairs if s == "gradcam"} == {"internal_test"}


def test_log_row_is_appended_inside_the_test_log_section(tmp_path):
    log = tmp_path / "e.md"
    log.write_text(f"{gate.HEADING}\n| a | b | c | d | e | f | g |\n|---|---|---|---|---|---|---|\n\n## Next\n| x |\n")
    row = rw.log_row("plane", "official", rw.REASON)
    rw.append_row(log, row)
    lines = log.read_text().split("\n")
    assert lines[3] == row and rw.APPROVED in row and "reproduction" in row
