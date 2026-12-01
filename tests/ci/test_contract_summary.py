"""The model-contract job-summary table on tiny hand-written reports."""

import json
import sys

import pytest

from btmri.utils.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import contract_summary  # noqa: E402

REPORT = {
    "n_cases": 9,
    "max_prob_dev": 0.00025,
    "min_dice": 0.995,
    "weights_sha256_ok": True,
    "tolerances": {"prob_atol": 0.001, "min_dice": 0.99},
}


def write(tmp_path, report=REPORT):
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuites><testsuite tests="28" failures="0" errors="0" skipped="1" time="40.5"/></testsuites>')
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    return junit, path


def test_numbers_are_read_from_the_reports(tmp_path):
    row = contract_summary.table(*write(tmp_path)).splitlines()[-1]
    assert row == "| 27 | 0 | 1 | 9 | 2.50e-04 (atol 0.001) | 0.9950 (>= 0.99) | yes | 40.5 |"


def test_a_weights_mismatch_is_shown_not_hidden(tmp_path):
    row = contract_summary.table(
        *write(tmp_path, {**REPORT, "weights_sha256_ok": False, "min_dice": None})
    ).splitlines()[-1]
    assert "| n/a (>= 0.99) | NO |" in row


def test_a_missing_report_is_an_error(tmp_path):
    with pytest.raises(OSError):
        contract_summary.table(tmp_path / "absent.xml", tmp_path / "absent.json")
