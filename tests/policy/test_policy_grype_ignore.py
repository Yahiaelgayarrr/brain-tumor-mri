"""Policy (g), the scan ignore file: each rule has a file that breaks it and must fail with its line (P8a.6).

Local extension of C4. Pure Python: the check reads YAML, so no Docker is needed.
"""

from __future__ import annotations

SCRIPT = "policy_grype_ignore.py"
REASON = "The vulnerable filter is not part of the library that the image ships."
PATH = "configs/docker/grype-ignore.yaml"


def run(repo, run_policy, text: str | None, *extra: str):
    if text is not None:
        repo.write(PATH, text)
    repo.commit()
    return run_policy(SCRIPT, "--root", str(repo.root), "--today", "2026-12-02", *extra)


def test_the_real_file_passes(run_policy):
    from btmri.utils.paths import REPO_ROOT

    assert run_policy(SCRIPT, "--root", str(REPO_ROOT))[0] == 0


def test_an_empty_list_passes(repo, run_policy):
    code, output = run(repo, run_policy, "ignore: []\n")
    assert code == 0 and "0 valid ignore entries" in output


def test_a_justified_entry_passes(repo, run_policy):
    code, output = run(
        repo, run_policy, f"ignore:\n  - {{id: CVE-2026-1234, reason: '{REASON}', expires: 2027-01-31}}\n"
    )
    assert code == 0 and "1 valid ignore entries" in output


def test_an_entry_without_a_reason_fails(repo, run_policy):
    code, output = run(repo, run_policy, "ignore:\n  - id: CVE-2026-1234\n")
    assert code == 1 and "no written reason" in output


def test_a_duplicate_id_fails(repo, run_policy):
    entry = f"  - {{id: CVE-2026-1234, reason: '{REASON}'}}\n"
    code, output = run(repo, run_policy, "ignore:\n" + entry + entry)
    assert code == 1 and "appears twice" in output


def test_an_expired_entry_fails(repo, run_policy):
    code, output = run(
        repo, run_policy, f"ignore:\n  - {{id: CVE-2026-1234, reason: '{REASON}', expires: 2026-01-01}}\n"
    )
    assert code == 1 and "expired on 2026-01-01" in output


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
