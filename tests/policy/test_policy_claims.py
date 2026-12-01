"""Policy (d), claims integrity: a missing cited file fails unless it is a listed, git-ignored, local-only path."""

from __future__ import annotations

import policy_claims
import pytest
import yaml

SCRIPT = "policy_claims.py"
LOCAL = "data/processed/clean_test_t1.csv"


def docs(repo, evidence: str, local_only: tuple[str, ...] = (LOCAL,), results_test: str = "assert True") -> None:
    """The smallest document set that ``check_docs --strict`` accepts, plus one cited evidence cell."""
    repo.write("docs/06_RUBRIC_MAP.md", f"| Item | Evidence | Status |\n|---|---|---|\n| a | {evidence} | Done |\n")
    repo.write("docs/RESULTS.md", "# Results\n")
    repo.write("docs/03_EXPERIMENTS.md", "# Runs\n")
    repo.write("docs/DEFENSE.md", "".join(f"## P{i}\nA sentence.\n" for i in range(8)))
    repo.write("docs/GLOSSARY.md", "| Term | Meaning |\n|---|---|\n| fold | one part of a split |\n")
    repo.write("reports/metrics/x.json", "{}\n")
    repo.write(".gitignore", "/data/\n")
    repo.write("tests/test_results_md.py", f"def test_results():\n    {results_test}\n")
    entries = [{"glob": g, "reason": "made-up entry"} for g in local_only]
    repo.write(policy_claims.LOCAL_ONLY, yaml.safe_dump({"paths": entries}))
    repo.commit()


def test_a_missing_local_only_path_passes_and_is_listed(repo, run_policy):
    docs(repo, "`reports/metrics/x.json`, `clean_test_t1.csv`")
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 0 and "local-only, not checked here (1)" in output
    assert "  - docs/06_RUBRIC_MAP.md: clean_test_t1.csv" in output


def test_a_local_only_path_that_exists_is_checked_not_listed(repo, run_policy):
    docs(repo, "`data/processed/clean_test_t1.csv`")
    repo.write(LOCAL, "basename\n")
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 0 and "local-only, not checked here (0)" in output


@pytest.mark.parametrize("name", ["reports/metrics/absent.json", "absent.json"])
def test_a_missing_path_that_is_not_local_only_fails(repo, run_policy, name):
    docs(repo, f"`{name}`")
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and f"missing path: docs/06_RUBRIC_MAP.md: {name}" in output


def test_a_local_only_entry_that_git_does_not_ignore_fails(repo, run_policy):
    docs(repo, "`reports/metrics/x.json`", local_only=(LOCAL, "reports/private.json"))
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and "reports/private.json is not git-ignored" in output


def test_a_failing_results_test_fails(repo, run_policy):
    docs(repo, "`reports/metrics/x.json`", results_test="assert 0.9712 == 0.9713")
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and "tests/test_results_md.py: FAILED" in output


def test_a_rubric_row_that_is_not_done_fails(repo, run_policy):
    docs(repo, "`reports/metrics/x.json`")
    repo.write("docs/06_RUBRIC_MAP.md", "| Item | Evidence | Status |\n|---|---|---|\n| a | — | Planned |\n")
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and "rubric_status: a: Planned" in output


def test_local_only_entries_are_exact_paths():
    """A wildcard such as data/** would let a mistyped bare file name pass as local-only."""
    entries = policy_claims.load_local_only(policy_claims.common.REPO_ROOT / policy_claims.LOCAL_ONLY)
    assert entries and not any(c in e["glob"] for e in entries for c in "*?[")


def test_this_repository_passes(run_policy):
    code, output = run_policy(SCRIPT)
    assert code == 0, output
