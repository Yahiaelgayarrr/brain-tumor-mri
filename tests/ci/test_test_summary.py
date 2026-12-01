"""The CI job-summary table on two tiny hand-written reports."""

import sys

import pytest

from btmri.utils.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import test_summary  # noqa: E402


def test_counts_and_coverage_are_read_from_the_reports(tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuites><testsuite tests="10" failures="1" errors="1" skipped="2" time="3.25"/></testsuites>')
    coverage = tmp_path / "coverage.xml"
    coverage.write_text('<coverage line-rate="0.375"/>')
    assert test_summary.table(junit, coverage).splitlines()[-1] == "| 6 | 2 | 2 | 37.5% | 3.2 |"


def test_a_missing_report_is_an_error(tmp_path):
    with pytest.raises(OSError):
        test_summary.table(tmp_path / "absent.xml", tmp_path / "absent.xml")
