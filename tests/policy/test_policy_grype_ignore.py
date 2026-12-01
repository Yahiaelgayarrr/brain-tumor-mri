"""Policy (g), the scan ignore file: each rule has a file that breaks it and must fail with its line (P8a.6).

Local extension of C4. Pure Python: the check reads YAML, so no Docker is needed. The date rules matter here: the
required ``policy`` job must stay green when an entry expires (the scan gate enforces the date)
and must refuse a far-away date.
"""

from __future__ import annotations

SCRIPT = "policy_grype_ignore.py"
REASON = "The vulnerable filter is not part of the library that the image ships."
PATH = "configs/docker/grype-ignore.yaml"
ENTRY = (
    "ignore:\n  - id: CVE-2026-1234\n    package: ffmpeg\n    version: 9.0.2\n"
    "    location: /opt/venv/lib/python3.11/site-packages/opencv_python_headless.libs/*\n"
    f"    reason: '{REASON}'\n    expires: {{expires}}\n"
)


def run(repo, run_policy, text: str | None, *extra: str, today: str = "2026-12-02"):
    if text is not None:
        repo.write(PATH, text)
    repo.commit()
    return run_policy(SCRIPT, "--root", str(repo.root), "--today", today, *extra)


def test_the_real_file_passes(run_policy):
    from btmri.utils.paths import REPO_ROOT

    assert run_policy(SCRIPT, "--root", str(REPO_ROOT))[0] == 0


def test_an_empty_list_passes(repo, run_policy):
    code, output = run(repo, run_policy, "ignore: []\n")
    assert code == 0 and "0 valid ignore entries" in output


def test_a_narrow_justified_entry_passes(repo, run_policy):
    code, output = run(repo, run_policy, ENTRY.format(expires="2027-01-01"))
    assert code == 0 and "1 valid ignore entries" in output


def test_an_entry_without_a_reason_fails(repo, run_policy):
    code, output = run(repo, run_policy, ENTRY.replace(f"    reason: '{REASON}'\n", "").format(expires="2027-01-01"))
    assert code == 1 and "no written reason" in output


def test_a_blanket_location_fails(repo, run_policy):
    text = ENTRY.replace("/opt/venv/lib/python3.11/site-packages/opencv_python_headless.libs/*", "'*'")
    code, output = run(repo, run_policy, text.format(expires="2027-01-01"))
    assert code == 1 and "too broad" in output


def test_a_wildcard_package_fails(repo, run_policy):
    code, output = run(
        repo, run_policy, ENTRY.replace("package: ffmpeg", "package: 'ff*'").format(expires="2027-01-01")
    )
    assert code == 1 and "wildcard" in output


def test_a_missing_expiry_fails(repo, run_policy):
    code, output = run(repo, run_policy, ENTRY.replace("    expires: {expires}\n", "").replace("{expires}", ""))
    assert code == 1 and "no expires date" in output


def test_an_expiry_more_than_90_days_away_fails(repo, run_policy):
    code, output = run(repo, run_policy, ENTRY.format(expires="2027-06-01"))
    assert code == 1 and "more than 90 days away" in output


def test_an_expired_entry_does_not_turn_the_policy_red(repo, run_policy):
    """The calendar must never break main through this job: a year later the same file still passes."""
    code, output = run(repo, run_policy, ENTRY.format(expires="2027-01-01"), today="2027-12-31")
    assert code == 0, output


def test_a_duplicate_fails(repo, run_policy):
    entry = ENTRY.format(expires="2027-01-01")
    code, output = run(repo, run_policy, entry + entry.split("\n", 1)[1])
    assert code == 1 and "appears twice" in output


def test_a_malformed_file_fails(repo, run_policy):
    code, output = run(repo, run_policy, "ignore: [\n")
    assert code == 1 and "not valid YAML" in output


def test_a_missing_file_cannot_run(repo, run_policy):
    repo.write("README.md", "x")
    code, output = run(repo, run_policy, None)
    assert code == 2 and "CANNOT RUN" in output


def test_the_json_summary_is_written(repo, run_policy, tmp_path):
    target = tmp_path / "summary.json"
    code, _ = run(repo, run_policy, "ignore: []\n", "--json", str(target))
    assert code == 0 and '"entries": 0' in target.read_text()
