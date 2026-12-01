"""P7.3 (R3): tolerance table boundaries, config diff and the rule that a retraining cannot write a released run."""

import pytest

from btmri.report.repro_retrain import (
    MODEL_PLAN,
    add_bands,
    binary_accuracy,
    config_diff,
    places,
    same_history,
    tolerance_table,
)
from btmri.train.runs import claim_repro_id, phase_of
from btmri.utils.paths import LOGS


def _verdict(original, reproduced, tolerance):
    item = {"quantity": "q", "original": original, "reproduced": reproduced, "tolerance": tolerance, "source": "s"}
    return tolerance_table([item])[0]["verdict"]


@pytest.mark.parametrize(
    "original, reproduced, tolerance, expected",
    [
        (0.9639, 0.9739, 0.010, "PASS"),  # exactly +tolerance
        (0.9639, 0.9539, 0.010, "PASS"),  # exactly -tolerance
        (0.9639, 0.9740, 0.010, "OUTSIDE"),
        (0.9639, 0.9538, 0.010, "OUTSIDE"),
        (0.776, 0.826, 0.05, "PASS"),
        (0.776, 0.8261, 0.05, "OUTSIDE"),
        (42, 42, 0, "PASS"),  # "equal" rows
        (42, 41, 0, "OUTSIDE"),
        (0.30, 0.35, 0, "OUTSIDE"),
        (0.30, None, 0, "OUTSIDE"),  # nothing reproduced
    ],
)
def test_tolerance_boundaries(original, reproduced, tolerance, expected):
    assert _verdict(original, reproduced, tolerance) == expected


def test_tolerance_table_keeps_the_signed_difference():
    row = tolerance_table([{"quantity": "q", "original": 1.0, "reproduced": 0.75, "tolerance": 0.5, "source": "s"}])[0]
    assert row["difference"] == -0.25 and row["verdict"] == "PASS" and row["source"] == "s"


def test_config_diff_by_hand():
    a = {"x": 1, "n": {"y": 2, "z": 3}, "only_a": 4}
    b = {"x": 1, "n": {"y": 5, "z": 3}}
    assert config_diff(a, b) == {"n.y": [2, 5], "only_a": [4, "<absent>"]}
    assert config_diff(a, a) == {}


def test_retraining_ids_cannot_name_a_released_run(tmp_path):
    for released, kind in (("P3-CLS-006", "CLS"), ("P3-PLN-002", "PLN"), ("P4-SEG-005", "SEG")):
        with pytest.raises(ValueError):
            claim_repro_id(released, kind, tmp_path)
    assert claim_repro_id("P7-CLS-001", "CLS", tmp_path) == "P7-CLS-001"
    assert phase_of("P7-CLS-001", 3) == 7 and phase_of("P4-SEG-005", 3) == 4 and phase_of("fake", 3) == 3


def test_run_ids_and_smoke_places():
    assert all(m.new.startswith("P7-") and m.smoke.startswith("P7-") for m in MODEL_PLAN.values())
    smoke = places(True)
    assert all(LOGS in d.parents for d in (smoke.models, smoke.metrics, smoke.logs, smoke.preds("cls")))


@pytest.mark.parametrize(
    "reproduced, tolerance, far", [(1.0, 0.25, False), (1.5, 0.25, False), (1.75, 0.25, True), (1.1, 0.25, False)]
)
def test_far_outside_is_strictly_beyond_twice_the_band(reproduced, tolerance, far):
    item = {"quantity": "q", "original": 1.0, "reproduced": reproduced, "tolerance": tolerance, "source": "s"}
    row = add_bands(tolerance_table([item]))[0]
    assert row["far_outside"] is far and row["two_x_band"] == 0.5


def test_history_comparison_ignores_only_timing_and_memory():
    a = [{"epoch": 1, "val_loss": 0.5, "seconds": 3.0, "peak_vram_gb": 1.0}]
    assert same_history(a, [{"epoch": 1, "val_loss": 0.5, "seconds": 9.0, "peak_vram_gb": 2.0}])
    assert not same_history(a, [{"epoch": 1, "val_loss": 0.6, "seconds": 3.0, "peak_vram_gb": 1.0}])
    assert not same_history(a, a + a)


def test_binary_accuracy_by_hand():
    assert binary_accuracy(tp=3, tn=1, n=5) == 0.8


def test_a_rerun_starts_without_the_old_min_area_file(tmp_path):
    from btmri.eval.seg_runner import POSTPROCESS, configured_min_area
    from btmri.report.repro_retrain import forget_postprocess

    own, released = tmp_path / "P7-SEG-001", tmp_path / "P4-SEG-005"
    for folder in (own, released):
        folder.mkdir()
        (folder / POSTPROCESS).write_text('{"min_area": 42}')
    forget_postprocess(own)
    forget_postprocess(own)  # nothing to remove is fine
    assert configured_min_area(own, {"eval": {"min_area": 0}}) == (0, "config eval.min_area")
    with pytest.raises(ValueError):
        forget_postprocess(released)
    assert (released / POSTPROCESS).is_file()
