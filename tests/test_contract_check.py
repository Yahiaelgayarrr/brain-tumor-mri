"""P8a.5 (Brief K5): ``btmri.contract.check`` feeds the C5 comparison with the output of a command line (fake command).

The fake command answers with the golden file's own expected record, so the passing case needs no weights; every
failing case changes one thing the C5 rule must catch. No model, no network, no subprocess.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from btmri.contract import check, golden
from btmri.contract.synthetic import CASES

GOLDEN = golden.load_golden()


def fake_cli(overrides=None, wall=10.0):
    """A runner that returns the golden record of the case whose PNG it is given (matched by file name)."""
    expected = {c["name"]: c["expected"] for c in GOLDEN["cases"]}
    calls = []

    def run(path):
        name = path.stem.removeprefix("latency_")
        record = copy.deepcopy(expected[name])
        if "error" in record:
            record = {"schema_version": 1, "error": {"code": record["error"]["code"], "message": "x"}}
            status = 2
        else:
            record.setdefault("timings_ms", {"a": 1.0, "b": 2.0})
            status = 0
        if overrides and name in overrides:
            record = overrides[name](record)
        calls.append(name)
        return status, record, wall + len(calls)

    run.calls = calls
    return run


def test_every_case_that_equals_the_golden_file_passes(tmp_path):
    report = check.check_cases(GOLDEN, fake_cli(), tmp_path)
    assert report["all_ok"] is True and report["n_cases"] == len(GOLDEN["cases"])
    assert report["max_prob_dev"] == 0.0 and report["min_dice"] == 1.0
    assert report["tolerances"] == {"prob_atol": 0.001, "min_dice": 0.99}


def test_a_flipped_decision_is_caught(tmp_path):
    def flip(record):
        record["decision"]["tumor"] = not record["decision"]["tumor"]
        return record

    report = check.check_cases(GOLDEN, fake_cli({"head_blob": flip}), tmp_path)
    assert report["all_ok"] is False
    assert any("decision.tumor" in m for m in report["cases"]["head_blob"]["mismatches"])


def test_a_probability_drift_beyond_atol_is_caught_and_reported(tmp_path):
    def drift(record):
        record["decision"]["p_tumor"] += 2 * golden.PROB_ATOL
        return record

    report = check.check_cases(GOLDEN, fake_cli({"blank": drift}), tmp_path)
    assert report["cases"]["blank"]["ok"] is False
    assert report["max_prob_dev"] == pytest.approx(2 * golden.PROB_ATOL)


def test_a_drift_inside_atol_passes(tmp_path):
    def small(record):
        record["decision"]["p_tumor"] += golden.PROB_ATOL / 2
        return record

    assert check.check_cases(GOLDEN, fake_cli({"blank": small}), tmp_path)["all_ok"] is True


def test_a_moved_mask_lowers_the_dice_below_the_limit(tmp_path):
    def move(record):
        from btmri.inference import rle

        mask = rle.decode(record["segmentation"]["mask_rle"])
        record["segmentation"]["mask_rle"] = rle.encode(np.roll(mask, 12, axis=1))
        return record

    report = check.check_cases(GOLDEN, fake_cli({"head_blob": move}), tmp_path)
    assert report["cases"]["head_blob"]["ok"] is False
    assert report["min_dice"] < golden.MIN_DICE


def test_a_missing_warning_is_caught(tmp_path):
    def drop(record):
        record["warnings"] = []
        return record

    report = check.check_cases(GOLDEN, fake_cli({"blank": drop}), tmp_path)
    assert report["cases"]["blank"]["ok"] is False


def test_a_golden_case_without_a_generator_or_with_other_pixels_fails_instead_of_being_skipped(tmp_path):
    doc = copy.deepcopy(GOLDEN)
    doc["cases"][0]["name"] = "renamed"
    doc["cases"][1]["pixel_sha256"] = "0" * 64
    report = check.check_cases(doc, fake_cli(), tmp_path)
    assert report["all_ok"] is False
    assert "not in btmri.contract.synthetic" in report["cases"]["renamed"]["mismatches"][0]
    assert "pixel_sha256" in report["cases"][doc["cases"][1]["name"]]["mismatches"][0]


def test_a_command_that_does_not_exist_is_a_failed_case_not_a_traceback(tmp_path):
    run = check.subprocess_cli(["/nonexistent/btmri-command"])
    report = check.check_cases(GOLDEN, run, tmp_path)
    assert report["all_ok"] is False
    assert all(c["exit_status"] == 127 for c in report["cases"].values())


def test_latency_reports_first_call_median_and_p95_over_the_timed_runs(tmp_path):
    case = next(c for c in CASES if c.name == "head_blob")
    out = check.measure_latency(fake_cli(wall=100.0), case, tmp_path, runs=5)
    assert out["runs"] == 5 and out["first_call_wall_ms"] == 101.0
    assert out["wall_ms"] == {"median": 104.0, "p95": 106.0}  # calls 2..6 -> 102..106; first call excluded
    assert out["pipeline_ms"] == {"median": 3.0, "p95": 3.0}


def test_latency_stops_on_a_failed_call(tmp_path):
    case = next(c for c in CASES if c.name == "head_blob")
    bad = fake_cli({"head_blob": lambda r: {"schema_version": 1, "error": {"code": "x", "message": "y"}}})
    with pytest.raises(RuntimeError, match="latency run failed"):
        check.measure_latency(bad, case, tmp_path, runs=2)


@pytest.mark.parametrize(
    "values, q, expected", [([5, 1, 3], 50, 3), ([5, 1, 3], 95, 5), ([1, 2, 3, 4, 5, 6, 7], 95, 7)]
)
def test_percentile_is_nearest_rank(values, q, expected):
    assert check.percentile(values, q) == expected


def test_main_exit_status_follows_the_report(tmp_path, monkeypatch, capsys):
    path = tmp_path / "g.json"
    path.write_text(json.dumps(GOLDEN))
    monkeypatch.setattr(check, "subprocess_cli", lambda command: fake_cli())
    assert check.main(["--golden", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["all_ok"] is True
    monkeypatch.setattr(
        check,
        "subprocess_cli",
        lambda command: fake_cli({"blank": lambda r: {**r, "decision": {**r["decision"], "tumor": False}}}),
    )
    assert check.main(["--golden", str(path)]) == 1
    assert check.main(["--golden", str(tmp_path / "missing.json")]) == 2
