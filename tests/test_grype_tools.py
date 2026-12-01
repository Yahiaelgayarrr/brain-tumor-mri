"""P8a.6 (Brief K7): the image-scan gate, the severity table and the ignore-file reader.

Docker-free and network-free: a small made-up Grype report stands in for a scan. Each rule of the ignore file has a file
that breaks it (the policy script is exercised in tests/policy/test_policy_grype_ignore.py).
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import pytest

from btmri.utils.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "docker"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci" / "policy"))
import grype_report as report  # noqa: E402
import policy_grype_ignore as ignore_file  # noqa: E402

TODAY = datetime.date(2026, 12, 2)
GOOD_REASON = "The vulnerable filter is not part of the library that the image ships."


def match(vuln_id: str, severity: str, fix_state: str, package: str = "ffmpeg", related: tuple[str, ...] = ()) -> dict:
    return {
        "vulnerability": {
            "id": vuln_id,
            "severity": severity,
            "fix": {"state": fix_state, "versions": ["9.1"] if fix_state == "fixed" else []},
        },
        "relatedVulnerabilities": [{"id": r} for r in related],
        "artifact": {
            "name": package,
            "version": "9.0.2",
            "type": "binary",
            "locations": [{"path": "/opt/venv/libav.so"}],
        },
    }


def grype_doc(*matches: dict, version: str = "0.122.1") -> dict:
    return {
        "matches": list(matches),
        "distro": {"name": "debian", "version": "13.8"},
        "descriptor": {"name": "grype", "version": version},
    }


def entries(text: str) -> tuple[list, list]:
    return ignore_file.parse_ignore(text, TODAY)


# ------------------------------------------------------------------ the ignore file
def test_the_committed_ignore_file_is_valid():
    ignores = ignore_file.load_ignore(REPO_ROOT / ignore_file.IGNORE_FILE, TODAY)
    assert all(e.reason for e in ignores)


def test_an_empty_list_is_valid():
    assert entries("ignore: []\n") == ([], [])
    assert entries("ignore:\n") == ([], [])


def test_a_complete_entry_is_read():
    got, problems = entries(f"ignore:\n  - id: cve-2026-1234\n    reason: '{GOOD_REASON}'\n    expires: 2027-01-31\n")
    assert problems == []
    assert got[0].id == "CVE-2026-1234" and got[0].expires == datetime.date(2027, 1, 31)


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("ignore:\n  - id: CVE-2026-1234\n", "no written reason"),
        ("ignore:\n  - id: CVE-2026-1234\n    reason: ''\n", "no written reason"),
        ("ignore:\n  - id: CVE-2026-1234\n    reason: TODO\n", "too short or a placeholder"),
        ("ignore:\n  - id: CVE-2026-1234\n    reason: not relevant\n", "too short or a placeholder"),
        ("ignore:\n  - reason: 'x'\n", "is not a CVE"),
        ("ignore:\n  - id: SOME-BUG\n    reason: '" + GOOD_REASON + "'\n", "is not a CVE"),
        (
            "ignore:\n  - {id: CVE-2026-1234, reason: '"
            + GOOD_REASON
            + "'}\n  - {id: cve-2026-1234, reason: '"
            + GOOD_REASON
            + "'}\n",
            "appears twice",
        ),
        (
            "ignore:\n  - {id: CVE-2026-1234, reason: '" + GOOD_REASON + "', expires: 2026-12-01}\n",
            "expired on 2026-12-01",
        ),
        ("ignore:\n  - {id: CVE-2026-1234, reason: '" + GOOD_REASON + "', expires: soon}\n", "not a date"),
        ("ignore:\n  - {id: CVE-2026-1234, reason: '" + GOOD_REASON + "', note: x}\n", "unknown key 'note'"),
        ("ignore:\n  - just a string\n", "must be a mapping"),
        ("ignore: CVE-2026-1234\n", "must be a list"),
        ("ignored: []\n", "unknown top-level key 'ignored'"),
        ("- CVE-2026-1234\n", "must be a mapping"),
        ("ignore: [\n", "not valid YAML"),
    ],
)
def test_each_rule_has_a_file_that_breaks_it(text, needle):
    _, problems = entries(text)
    assert any(needle in p for p in problems), problems


def test_a_broken_entry_is_not_returned_so_it_can_never_mute_anything():
    got, problems = entries("ignore:\n  - {id: CVE-2026-1234, reason: TODO}\n")
    assert got == [] and problems


def test_load_ignore_raises_with_every_problem(tmp_path: Path):
    path = tmp_path / "ignore.yaml"
    path.write_text("ignore:\n  - {id: CVE-2026-1, reason: x}\n")
    with pytest.raises(ValueError, match="is not a CVE"):
        ignore_file.load_ignore(path, TODAY)


# ------------------------------------------------------------------ the gate and the table
def test_a_critical_finding_with_a_fix_fails_the_gate():
    summary = report.summarize(grype_doc(match("CVE-2026-1", "Critical", "fixed")), [])
    assert summary["gate"]["passed"] is False
    assert summary["gate"]["failing"][0]["id"] == "CVE-2026-1"


@pytest.mark.parametrize(
    ("severity", "fix_state"),
    [("Critical", "not-fixed"), ("Critical", "wont-fix"), ("Critical", "none"), ("High", "fixed"), ("Medium", "fixed")],
)
def test_only_critical_with_a_fix_fails(severity, fix_state):
    assert report.summarize(grype_doc(match("CVE-2026-1", severity, fix_state)), [])["gate"]["passed"] is True


def test_an_ignored_critical_passes_but_is_still_counted_and_listed():
    ignores = [ignore_file.IgnoreEntry("CVE-2026-1", GOOD_REASON)]
    summary = report.summarize(
        grype_doc(match("CVE-2026-1", "Critical", "fixed"), match("CVE-2026-2", "High", "fixed")), ignores
    )
    assert summary["gate"]["passed"] is True
    assert summary["counts"]["Critical"] == {"found": 1, "fix_available": 1, "ignored": 1}
    assert summary["ignored"][0]["matched"] == [{"id": "CVE-2026-1", "package": "ffmpeg", "version": "9.0.2"}]


def test_a_related_cve_id_matches_an_ignore_entry():
    ignores = [ignore_file.IgnoreEntry("CVE-2026-9", GOOD_REASON)]
    summary = report.summarize(
        grype_doc(match("GHSA-aaaa-bbbb-cccc", "Critical", "fixed", related=("CVE-2026-9",))), ignores
    )
    assert summary["gate"]["passed"] is True


def test_an_ignore_entry_does_not_cover_another_id():
    ignores = [ignore_file.IgnoreEntry("CVE-2026-1", GOOD_REASON)]
    summary = report.summarize(grype_doc(match("CVE-2026-10", "Critical", "fixed")), ignores)
    assert summary["gate"]["passed"] is False


def test_counts_and_unknown_severities():
    summary = report.summarize(
        grype_doc(
            match("CVE-1-0001", "High", "fixed"),
            match("CVE-1-0002", "High", "wont-fix"),
            match("CVE-1-0003", "weird", "fixed"),
            match("CVE-1-0001", "High", "fixed", package="other"),
        ),
        [],
    )
    assert summary["counts"]["High"] == {"found": 3, "fix_available": 2, "ignored": 0}
    assert summary["counts"]["Unknown"]["found"] == 1
    assert summary["n_findings"] == 4 and summary["n_unique_ids"] == 3


def test_the_severity_table_is_rendered():
    summary = report.summarize(
        grype_doc(match("CVE-2026-1", "Critical", "fixed"), match("CVE-2026-2", "Low", "not-fixed")), []
    )
    text = report.render_markdown(
        summary, {"image": "btmri:local", "distro": "debian 13.8", "grype_version": "0.122.1", "db_built": "2026-12-01"}
    )
    assert "| Critical | 1 | 1 | 0 |" in text
    assert "| Low | 1 | 0 | 0 |" in text
    assert "| **total** | **2** | **1** | **0** |" in text
    assert "Gate: FAILED" in text and "CVE-2026-1" in text and "fixed in | where" in text


def test_the_table_of_a_passing_scan_says_so():
    text = report.render_markdown(report.summarize(grype_doc(), []), {})
    assert "Gate: passed" in text and "| **total** | **0** | **0** | **0** |" in text


# ------------------------------------------------------------------ the command
def run_main(tmp_path: Path, doc: dict, ignore_text: str = "ignore: []\n", *extra: str) -> int:
    (tmp_path / "grype.json").write_text(json.dumps(doc))
    (tmp_path / "ignore.yaml").write_text(ignore_text)
    return report.main(
        [
            "--report",
            str(tmp_path / "grype.json"),
            "--ignore",
            str(tmp_path / "ignore.yaml"),
            "--json-out",
            str(tmp_path / "out.json"),
            "--markdown-out",
            str(tmp_path / "out.md"),
            "--today",
            "2026-12-02",
            *extra,
        ]
    )


def test_main_exit_codes(tmp_path: Path, capsys):
    assert run_main(tmp_path, grype_doc(match("CVE-2026-1", "High", "fixed"))) == 0
    assert json.loads((tmp_path / "out.json").read_text())["gate"]["passed"] is True
    assert run_main(tmp_path, grype_doc(match("CVE-2026-1", "Critical", "fixed"))) == 1
    assert "Gate: FAILED" in (tmp_path / "out.md").read_text()
    capsys.readouterr()


def test_main_cannot_run_on_an_invalid_ignore_file(tmp_path: Path, capsys):
    assert run_main(tmp_path, grype_doc(), "ignore:\n  - {id: CVE-2026-1, reason: x}\n") == 2
    assert "CANNOT RUN" in capsys.readouterr().err


def test_main_refuses_a_report_from_another_grype_version(tmp_path: Path, capsys):
    assert run_main(tmp_path, grype_doc(version="0.100.0"), "ignore: []\n", "--grype-version", "0.122.1") == 2
    assert "the pin is 0.122.1" in capsys.readouterr().err


def test_main_cannot_run_on_a_missing_report(tmp_path: Path, capsys):
    assert report.main(["--report", str(tmp_path / "none.json")]) == 2
    capsys.readouterr()
