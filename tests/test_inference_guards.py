"""D-020/A21 guards: the pure function, the selection rule, and (with models) the cases the guard exists for."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from btmri.inference import InputError, load_models, predict
from btmri.inference.guard_sweep import choose_threshold
from btmri.inference.guards import evaluate_guards, input_warnings, rotation_inputs
from btmri.inference.parity import val_rows
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config(repo_path("configs/p6_inference.yaml"))
WEIGHTS = [repo_path(CFG["paths"]["models_dir"]) / CFG[k]["run_id"] / CFG[k]["weights"] for k in ("classifier", "plane", "segmenter")]
needs_models = pytest.mark.skipif(not all(p.is_file() for p in WEIGHTS), reason="models/ checkpoints are absent (git-ignored)")

A21_TEXT = ("No tumor was found, but the result changes when the image is rotated. Check that the slice is upright and in standard "
            "orientation; treat this result with caution.")


def run(p, tumor, types=None, max_prob=0.99, t=0.25, **kw):
    types = types or ["gl" if d else None for d in tumor]
    warnings, notes = evaluate_guards(p, tumor, types, max_prob, t, **kw)
    return [w["code"] for w in warnings], [n["code"] for n in notes]


NO = [False, False, False, False]


def test_missed_tumor_fires_when_a_rotation_says_tumor():
    for r in (1, 2, 3):
        tumor = list(NO)
        tumor[r] = True
        assert run([0.45, 0.5, 0.5, 0.5], tumor, t=0.5) == (["missed_tumor"], [])
    warnings, _ = evaluate_guards([0.4, 0.6, 0.4, 0.4], [False, True, False, False], [None, "me", None, None], 0.9, 0.5)
    assert warnings == [{"code": "missed_tumor", "severity": "warning", "message": A21_TEXT}]


def test_missed_tumor_fires_on_a_rise_of_p_tumor_with_an_inclusive_boundary():
    # binary-exact values, so the boundary is a real boundary
    assert run([0.125, 0.125, 0.375, 0.125], NO, t=0.25) == (["missed_tumor"], [])
    assert run([0.125, 0.125, 0.3749, 0.125], NO, t=0.25) == ([], [])
    assert run([0.125, 0.125, 0.375, 0.125], NO, t=0.2500001) == ([], [])
    assert run([0.4, 0.01, 0.01, 0.01], NO, t=0.2) == ([], [])                  # a FALL of P(tumor) is not a rise


def test_upright_tumor_never_gets_missed_tumor():
    for tumor in ([True, False, False, False], [True, True, True, True], [True, False, True, False]):
        assert "missed_tumor" not in run([0.55, 0.99, 0.01, 0.99], tumor, t=0.2)[0]


def test_orientation_sensitivity_note():
    p = [0.9, 0.9, 0.9, 0.9]
    assert run(p, [True] * 4, ["gl"] * 4) == ([], [])
    assert run(p, [True, True, False, True], ["gl", "gl", None, "gl"]) == ([], ["orientation_sensitivity"])
    assert run(p, [True] * 4, ["gl", "gl", "me", "gl"]) == ([], ["orientation_sensitivity"])
    assert run(p, [True] * 4, ["pi"] * 4) == ([], [])
    assert "orientation_sensitivity" not in run(p, [False, True, True, True])[1]           # upright "no tumor": a warning instead


def test_uncertain_notice_is_strictly_below_the_limit():
    p, tumor = [0.9] * 4, [True] * 4
    assert run(p, tumor, max_prob=0.6) == ([], [])
    assert run(p, tumor, max_prob=0.5999) == ([], ["uncertain"])
    assert run(p, tumor, max_prob=0.65, uncertainty=0.7) == ([], ["uncertain"])


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        evaluate_guards([0.1] * 3, NO[:3], [None] * 3, 0.9, 0.25)
    with pytest.raises(ValueError):
        evaluate_guards([0.1] * 4, NO, [None] * 4, 0.9, 0.0)


def test_rotation_inputs_apply_the_a15_rule():
    probs = [[0.2, 0.2, 0.09, 0.51], [0.2, 0.2, 0.1, 0.5], [0.1, 0.7, 0.1, 0.1], [0.0, 0.0, 0.0, 1.0]]
    got = rotation_inputs(probs, ["gl", "me", "pi", "no"], 0.5)
    assert got["decision_rot"] == [False, True, True, False]
    assert got["type_rot"][0] is None and got["type_rot"][2] == "me"
    assert got["max_prob"] == pytest.approx(0.51) and got["p_tumor_rot"][3] == pytest.approx(0.0)


def test_input_warnings():
    codes = lambda *a: [w["code"] for w in input_warnings(*a)]
    assert codes((128, 500), False, 128) == []
    assert codes((127, 500), False, 128) == ["small_input"]
    assert codes((500, 100), True, 128) == ["no_brain_region", "small_input"]


def test_selection_rule_takes_the_smallest_qualifying_t():
    grid = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    pick = lambda rates: choose_threshold(dict(zip(grid, rates)), 0.05, 0.10)
    assert pick([0.09, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02])["chosen_t"] == 0.25          # <= 5% is inclusive, smallest wins
    assert pick([0.0] * 7)["chosen_t"] == 0.20
    none = pick([0.09, 0.08, 0.08, 0.07, 0.07, 0.06, 0.06])
    assert none["chosen_t"] == 0.50 and not none["any_t_qualifies"] and not none["d020_revisit"]
    assert pick([0.2] * 7)["d020_revisit"]


def test_configured_threshold_is_the_one_the_sweep_chose():
    record = json.loads(repo_path(CFG["guard_sweep"]["metrics_json"]).read_text())["metrics"]
    fw = {float(t): row["rate"] for t, row in record["false_warning"]["table"].items()}
    sc = CFG["guard_sweep"]
    assert CFG["guard"]["threshold"] == record["selection"]["chosen_t"]
    assert record["selection"] == choose_threshold(fw, sc["max_false_warning"], sc["revisit_above"])
    assert record["selection"]["fw_at_chosen_t"] <= sc["revisit_above"] and not record["selection"]["d020_revisit"]


# ------------------------------------------------------------------ through predict()
def test_corrupt_bytes_raise_input_error():
    with pytest.raises(InputError):
        predict(b"\x89PNG\r\n\x1a\nnot really a png")


@pytest.mark.models
@needs_models
def test_small_input_warning():
    image = np.zeros((100, 100), np.uint8)
    image[20:85, 25:75] = 120
    out = predict(image)
    assert [w["code"] for w in out["warnings"] if w["code"] == "small_input"] == ["small_input"]
    assert all(w["code"] != "small_input" for w in predict(np.pad(image, 14))["warnings"])       # 128 px is not small


@pytest.mark.data
@pytest.mark.models
@pytest.mark.gpu
@needs_models
def test_rotated_tumor_that_is_missed_gets_the_warning():
    """A real fold-0 val tumor image that P5 found flipping to "no tumor" when rotated 90 degrees clockwise (the surest flip)."""
    if load_models().device.type != "cuda":
        pytest.skip("the flip was established on the GPU (bf16)")
    meta = val_rows(CFG)                                    # asserts: dev, fold 0, on neither held-out list
    table = pd.read_parquet(repo_path(CFG["guard_sweep"]["p5_table"]))
    flips = table[(table["transform"] == "rot90cw") & (table["class_code"] != "no") & (table["pred"] == "no")]
    name = flips.sort_values(["p_no", "image_id"], ascending=[False, True])["image_id"].iat[0]
    path = repo_path(CFG["parity"]["raw_dir"]) / meta.at[name, "rel_path"]
    upright = predict(path)
    assert upright["detection"]["tumor"] and all(w["code"] != "missed_tumor" for w in upright["warnings"])
    rotated = predict(path, rotate=90)
    assert not rotated["detection"]["tumor"]
    assert [w["message"] for w in rotated["warnings"] if w["code"] == "missed_tumor"] == [A21_TEXT]
