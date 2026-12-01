"""P7.9: the Phase 7 report is what its template renders from the committed files, and cites only files that exist."""

import re

from btmri.report import p7_report as R
from btmri.report import public_docs as P
from btmri.utils.paths import REPO_ROOT

FILE = re.compile(r"`((?:reports|tests|configs|docs)/[\w./-]+\.\w+)`")


def report() -> str:
    return R.REPORT.read_text(encoding="utf-8")


def test_report_equals_a_fresh_rendering():
    assert report() == R.render(R.TEMPLATE.read_text(encoding="utf-8")), "stale: run python -m btmri.report.p7_report"
    assert "{{" not in report()


def test_template_holds_no_hand_typed_measurements():
    prose = P.PLACEHOLDER.sub("", R.TEMPLATE.read_text(encoding="utf-8"))
    prose = re.sub(r"(?m)^#+ \d+\.\d+|§\d+(?:\.\d+)?", "", prose)
    assert set(re.findall(r"(?<![\w.])\d+\.\d+", prose)) <= {"1.0", "0.99"}
    assert not re.search(r"\d+ ?/ ?\d{2,}|\d%", prose)


def test_status_and_required_items():
    text = report()
    assert "Accepted by the Director 2026-12-01 ~03:30; tagged v1.0 (2f69662), docs patch v1.0.1." in text
    assert all(f"| R{i} " in text for i in range(1, 10))
    assert all(f"- Q{i}. " in text for i in range(1, 5))


def test_cited_files_exist():
    missing = sorted({c for c in FILE.findall(report()) if not (REPO_ROOT / c).exists()})
    assert not missing


def test_junit_counts(tmp_path):
    xml = tmp_path / "j.xml"
    xml.write_text('<testsuites><testsuite tests="5" failures="1" errors="0" skipped="2"/></testsuites>')
    assert R.junit_counts(xml) == {"tests": 5, "failures": 1, "errors": 0, "skipped": 2, "passed": 2}
