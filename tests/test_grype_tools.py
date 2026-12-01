"""P8a.6 (Brief K7): the image-scan gate, the severity table, the ignore-file reader and the libavfilter premise check.

Docker-free and network-free: a small made-up Grype report stands in for a scan. Each rule of the ignore file has a file
that breaks it (the policy script itself is exercised in tests/policy/test_policy_grype_ignore.py).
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
import check_image_contents as contents  # noqa: E402
import grype_report as report  # noqa: E402
import policy_grype_ignore as ignore_file  # noqa: E402

TODAY = datetime.date(2026, 12, 2)
LIBS = "/opt/venv/lib/python3.11/site-packages/opencv_python_headless.libs"
GOOD_REASON = "The vulnerable filter is not part of the library that the image ships."


def entry_text(**override: str) -> str:
    """One ignore-file entry as YAML text; ``override`` replaces a field, a value ``None`` leaves it out."""
    fields = {
        "id": "CVE-2026-1234",
        "package": "ffmpeg",
        "version": "9.0.2",
        "location": f"{LIBS}/*",
        "reason": f"'{GOOD_REASON}'",
        "expires": "2027-01-01",
    }
    fields.update(override)
    body = "".join(f"    {k}: {v}\n" for k, v in fields.items() if v is not None)
    return "ignore:\n  -" + body[3:]


def entry(**override) -> ignore_file.IgnoreEntry:
    got, problems = ignore_file.parse_ignore(entry_text(**override), TODAY)
    assert problems == [], problems
    return got[0]


def match(
    vuln_id: str,
    severity: str,
    fix_state: str,
    package: str = "ffmpeg",
    related: tuple[str, ...] = (),
    version: str = "9.0.2",
    paths: tuple[str, ...] = (f"{LIBS}/libavcodec.so",),
) -> dict:
    return {
        "vulnerability": {
            "id": vuln_id,
            "severity": severity,
            "fix": {"state": fix_state, "versions": ["9.1"] if fix_state == "fixed" else []},
        },
        "relatedVulnerabilities": [{"id": r} for r in related],
        "artifact": {"name": package, "version": version, "type": "binary", "locations": [{"path": p} for p in paths]},
    }


def grype_doc(*matches: dict, version: str = "0.122.1") -> dict:
    return {
        "matches": list(matches),
        "distro": {"name": "debian", "version": "13.8"},
        "descriptor": {"name": "grype", "version": version},
    }


def parse(text: str) -> tuple[list, list]:
    return ignore_file.parse_ignore(text, TODAY)


# ------------------------------------------------------------------ the ignore file
def test_the_committed_ignore_file_is_valid_and_narrow():
    ignores = ignore_file.load_ignore(REPO_ROOT / ignore_file.IGNORE_FILE, TODAY)
    assert {e.id for e in ignores} == {"CVE-2026-135736", "CVE-2026-135743"}
    for e in ignores:
        assert (e.package, e.version) == ("ffmpeg", "9.0.2")
        assert e.location.endswith("opencv_python_headless.libs/*") and e.expires == datetime.date(2027, 1, 1)
        # the evidence the Sub-Director asked for is in the reason, so that it can be re-checked
        for needle in ("5.1.0.95", "libavfilter", "cv2.imread", "2026-11-17", "2026-11-20", "2026-12-02", "2026-12-01"):
            assert needle in e.reason, (e.id, needle)


def test_an_empty_list_is_valid():
    assert parse("ignore: []\n") == ([], [])
    assert parse("ignore:\n") == ([], [])


def test_a_complete_entry_is_read():
    got, problems = parse(entry_text(id="cve-2026-1234"))
    assert problems == []
    assert got[0].id == "CVE-2026-1234" and got[0].expires == datetime.date(2027, 1, 1)


BROKEN = [
    (entry_text(reason=None), "has no written reason"),
    (entry_text(reason="''"), "has no written reason"),
    (entry_text(reason="TODO"), "too short or a placeholder"),
    (entry_text(reason="not relevant"), "too short or a placeholder"),
    (entry_text(id=None), "is not a CVE"),
    (entry_text(id="SOME-BUG"), "is not a CVE"),
    (entry_text(package=None), "package is missing"),
    (entry_text(package="'ff*'"), "must not contain a wildcard"),
    (entry_text(version=None), "version is missing"),
    (entry_text(version="'9.*'"), "must not contain a wildcard"),
    (entry_text(location=None), "location is missing"),
    (entry_text(location="'*'"), "too broad"),
    (entry_text(location="'/*'"), "too broad"),
    (entry_text(location="'/opt/venv/*'"), "too broad"),
    (entry_text(location="relative/path/to/libs/*"), "too broad"),
    (entry_text(expires=None), "has no expires date"),
    (entry_text(expires="soon"), "is not a date"),
    (entry_text(expires="2027-03-15"), "more than 90 days away"),
    (entry_text(extra="x"), "unknown key 'extra'"),
    ("ignore:\n  - just a string\n", "must be a mapping"),
    ("ignore: CVE-2026-1234\n", "must be a list"),
    ("ignored: []\n", "unknown top-level key 'ignored'"),
    ("- CVE-2026-1234\n", "must be a mapping"),
    ("ignore: [\n", "not valid YAML"),
]


@pytest.mark.parametrize(("text", "needle"), BROKEN)
def test_each_rule_has_a_file_that_breaks_it(text, needle):
    got, problems = parse(text)
    assert any(needle in p for p in problems), problems
    assert got == []  # a broken entry is never returned, so it can never mute anything


def test_the_same_finding_in_the_same_place_twice_is_refused():
    body = entry_text()
    _, problems = parse(body + body.split("\n", 1)[1])
    assert any("appears twice" in p for p in problems), problems


def test_the_same_id_in_another_place_is_allowed():
    other = entry_text(location="/usr/lib/python3/dist-packages/foo.libs/*").split("\n", 1)[1]
    got, problems = parse(entry_text() + other)
    assert problems == [] and len(got) == 2


def test_an_expired_entry_is_not_a_format_problem():
    """The required policy job must never go red because of the calendar; the scan gate enforces the date."""
    got, problems = ignore_file.parse_ignore(entry_text(expires="2026-12-01"), TODAY)
    assert problems == [] and got[0].expired(TODAY)
    assert not got[0].expired(datetime.date(2026, 12, 1))


def test_load_ignore_raises_with_every_problem(tmp_path: Path):
    path = tmp_path / "ignore.yaml"
    path.write_text(entry_text(reason="x"))
    with pytest.raises(ValueError, match="too short"):
        ignore_file.load_ignore(path, TODAY)


# ------------------------------------------------------------------ the gate
def test_a_critical_finding_with_a_fix_fails_the_gate():
    summary = report.summarize(grype_doc(match("CVE-2026-1", "Critical", "fixed")), [], TODAY)
    assert summary["gate"]["passed"] is False
    assert summary["gate"]["failing"][0]["id"] == "CVE-2026-1"


@pytest.mark.parametrize(
    ("severity", "fix_state"),
    [("Critical", "not-fixed"), ("Critical", "wont-fix"), ("Critical", "none"), ("High", "fixed"), ("Medium", "fixed")],
)
def test_only_critical_with_a_fix_fails(severity, fix_state):
    assert report.summarize(grype_doc(match("CVE-2026-1", severity, fix_state)), [], TODAY)["gate"]["passed"] is True


def test_a_covering_entry_passes_but_the_finding_is_still_counted_and_listed():
    ignores = [entry(id="CVE-2026-1234")]
    doc = grype_doc(match("CVE-2026-1234", "Critical", "fixed"), match("CVE-2026-2", "High", "fixed"))
    summary = report.summarize(doc, ignores, TODAY)
    assert summary["gate"]["passed"] is True
    assert summary["counts"]["Critical"] == {"found": 1, "fix_available": 1, "ignored": 1}
    assert summary["ignored"][0]["matched"] == [{"id": "CVE-2026-1234", "package": "ffmpeg", "version": "9.0.2"}]


@pytest.mark.parametrize(
    "finding",
    [
        match("CVE-2026-1234", "Critical", "fixed", package="libfoo"),  # another package
        match("CVE-2026-1234", "Critical", "fixed", version="9.0.3"),  # another version
        match("CVE-2026-1234", "Critical", "fixed", paths=("/usr/lib/libavcodec.so",)),  # another place
        match(
            "CVE-2026-1234", "Critical", "fixed", paths=(f"{LIBS}/a.so", "/usr/lib/libavcodec.so")
        ),  # one place outside
        match("CVE-2026-1234", "Critical", "fixed", paths=()),  # no location at all
        match("CVE-2026-9999", "Critical", "fixed"),  # another id
    ],
)
def test_an_entry_covers_only_exactly_what_it_names(finding):
    summary = report.summarize(grype_doc(finding), [entry(id="CVE-2026-1234")], TODAY)
    assert summary["gate"]["passed"] is False


def test_a_related_cve_id_matches_an_entry():
    doc = grype_doc(match("GHSA-aaaa-bbbb-cccc", "Critical", "fixed", related=("CVE-2026-1234",)))
    assert report.summarize(doc, [entry(id="CVE-2026-1234")], TODAY)["gate"]["passed"] is True


def test_an_expired_entry_is_treated_as_not_ignored_and_the_gate_goes_red():
    doc = grype_doc(match("CVE-2026-1234", "Critical", "fixed"))
    ignores = [entry(id="CVE-2026-1234", expires="2026-12-20")]
    assert report.summarize(doc, ignores, datetime.date(2026, 12, 20))["gate"]["passed"] is True  # last valid day
    summary = report.summarize(doc, ignores, datetime.date(2026, 12, 21))
    assert summary["gate"]["passed"] is False
    assert summary["gate"]["failing"][0]["expired_entry"] is True
    assert summary["counts"]["Critical"]["ignored"] == 0
    assert summary["ignored"][0]["expired"] is True
    assert "its ignore entry has EXPIRED" in report.render_markdown(summary, {})


def test_high_findings_with_a_fix_are_noted_and_never_muted():
    doc = grype_doc(
        *(match(f"CVE-2026-{i}", "High", "fixed") for i in range(1, 4)), match("CVE-2026-9", "High", "wont-fix")
    )
    summary = report.summarize(doc, [], TODAY)
    assert summary["high_with_fix_not_ignored"] == [
        {"package": "ffmpeg", "version": "9.0.2", "fixed_in": "9.1", "count": 3}
    ]
    text = report.render_markdown(summary, {})
    assert "3 High finding(s) in ffmpeg 9.0.2 have a fix (fixed in 9.1)" in text and "not ignored" in text


def test_counts_and_unknown_severities():
    summary = report.summarize(
        grype_doc(
            match("CVE-1-0001", "High", "fixed"),
            match("CVE-1-0002", "High", "wont-fix"),
            match("CVE-1-0003", "weird", "fixed"),
            match("CVE-1-0001", "High", "fixed", package="other"),
        ),
        [],
        TODAY,
    )
    assert summary["counts"]["High"] == {"found": 3, "fix_available": 2, "ignored": 0}
    assert summary["counts"]["Unknown"]["found"] == 1
    assert summary["n_findings"] == 4 and summary["n_unique_ids"] == 3


def test_the_severity_table_is_rendered():
    doc = grype_doc(match("CVE-2026-1", "Critical", "fixed"), match("CVE-2026-2", "Low", "not-fixed"))
    meta = {"image": "btmri:local", "distro": "debian 13.8", "grype_version": "0.122.1", "db_built": "2026-12-01"}
    text = report.render_markdown(report.summarize(doc, [], TODAY), meta)
    assert "| Critical | 1 | 1 | 0 |" in text
    assert "| Low | 1 | 0 | 0 |" in text
    assert "| **total** | **2** | **1** | **0** |" in text
    assert "Gate: FAILED" in text and "CVE-2026-1" in text and "fixed in | note | where" in text


def test_the_table_of_a_passing_scan_says_so():
    text = report.render_markdown(report.summarize(grype_doc(), [], TODAY), {})
    assert "Gate: passed" in text and "| **total** | **0** | **0** | **0** |" in text


# ------------------------------------------------------------------ the command
def run_main(tmp_path: Path, doc: dict, ignore_text: str = "ignore: []\n", *extra: str) -> int:
    (tmp_path / "grype.json").write_text(json.dumps(doc))
    (tmp_path / "ignore.yaml").write_text(ignore_text)
    return report.main(
        [
            "--report", str(tmp_path / "grype.json"), "--ignore", str(tmp_path / "ignore.yaml"),
            "--json-out", str(tmp_path / "out.json"), "--markdown-out", str(tmp_path / "out.md"),
            "--today", "2026-12-02", *extra,
        ]
    )  # fmt: skip


def test_main_exit_codes(tmp_path: Path, capsys):
    assert run_main(tmp_path, grype_doc(match("CVE-2026-1", "High", "fixed"))) == 0
    assert json.loads((tmp_path / "out.json").read_text())["gate"]["passed"] is True
    assert run_main(tmp_path, grype_doc(match("CVE-2026-1", "Critical", "fixed"))) == 1
    assert "Gate: FAILED" in (tmp_path / "out.md").read_text()
    assert run_main(tmp_path, grype_doc(match("CVE-2026-1234", "Critical", "fixed")), entry_text()) == 0
    capsys.readouterr()


def test_main_an_expired_entry_goes_red(tmp_path: Path, capsys):
    doc = grype_doc(match("CVE-2026-1234", "Critical", "fixed"))
    assert run_main(tmp_path, doc, entry_text(expires="2026-12-01")) == 1
    capsys.readouterr()


def test_main_cannot_run_on_an_invalid_ignore_file(tmp_path: Path, capsys):
    assert run_main(tmp_path, grype_doc(), entry_text(reason="x")) == 2
    assert "CANNOT RUN" in capsys.readouterr().err


def test_main_refuses_a_report_from_another_grype_version(tmp_path: Path, capsys):
    assert run_main(tmp_path, grype_doc(version="0.100.0"), "ignore: []\n", "--grype-version", "0.122.1") == 2
    assert "the pin is 0.122.1" in capsys.readouterr().err


def test_main_cannot_run_on_a_missing_report(tmp_path: Path, capsys):
    assert report.main(["--report", str(tmp_path / "none.json")]) == 2
    capsys.readouterr()


# ------------------------------------------------------------------ the premise of the ffmpeg entries
CLEAN = [
    "app",
    "app/app",
    "opt/venv/lib/python3.11/site-packages/opencv_python_headless.libs/libavcodec-e863e0e1.so.63.1.102",
]


@pytest.mark.parametrize(
    "path",
    [
        "opt/venv/lib/python3.11/site-packages/opencv_python_headless.libs/libavfilter-1a2b3c4d.so.10.1.102",
        "usr/lib/x86_64-linux-gnu/libavfilter.so.10",
        "usr/lib/x86_64-linux-gnu/libavfilter.so",
        "./opt/other/libavfilter-abc.so",
    ],
)
def test_a_libavfilter_library_anywhere_in_the_image_fails_the_contents_check(path):
    problems = contents.check_paths([*CLEAN, path], expected_weights=0, metrics=set())
    assert any("libavfilter" in p for p in problems), problems


def test_the_libraries_the_wheel_really_ships_do_not_trigger_it():
    names = [
        "opt/venv/lib/python3.11/site-packages/opencv_python_headless.libs/" + n
        for n in (
            "libavcodec-e863e0e1.so.63.1.102",
            "libavformat-8812387e.so.63.1.102",
            "libswscale-e2f2e790.so.10.1.102",
        )
    ]
    assert contents.check_paths(names, expected_weights=0, metrics=set()) == []
