"""Policy (e), decision references: citing a record that does not exist fails, with the file and line.

The unknown IDs are formatted at run time, otherwise this file would break the check on its own repository.
"""

from __future__ import annotations

SCRIPT = "policy_decisions.py"
UNKNOWN = f"D-{99:03d}"
NEXT = f"D-{2:03d}"  # the number after the only record of the made-up repository
RECORDS = "# Decision records\n\n### D-001 A made-up record\n"


def tree(repo, files: dict[str, str]) -> None:
    repo.write("docs/02_DECISIONS.md", RECORDS)
    for name, content in files.items():
        repo.write(name, content)
    repo.commit()


def test_passes_when_every_cited_record_exists(repo, run_policy):
    tree(repo, {"docs/plan.md": "See D-001.\n", "src/a.py": '"""Why: D-001."""\n'})
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 0 and "2 text files" not in output


def test_a_document_citing_an_unknown_record_fails_with_file_and_line(repo, run_policy):
    tree(repo, {"docs/plan.md": f"A line.\nSee {UNKNOWN}.\n"})
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and f"docs/plan.md:2: {UNKNOWN} is cited but has no heading" in output


def test_code_citing_an_unknown_record_fails(repo, run_policy):
    tree(repo, {"src/a.py": f"x = 1  # {UNKNOWN}\n"})
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and f"src/a.py:1: {UNKNOWN}" in output


def test_announcing_the_next_number_is_not_a_citation(repo, run_policy):
    tree(repo, {"docs/state.md": f"- next decision = **{NEXT}**, next amendment = A2.\n"})
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 0 and "next-number reservation accepted at docs/state.md:1" in output


def test_only_the_next_number_can_be_announced(repo, run_policy):
    tree(repo, {"docs/state.md": f"next decision = {UNKNOWN}\n"})
    assert run_policy(SCRIPT, "--root", str(repo.root))[0] == 1


def test_the_next_number_cited_in_other_words_fails(repo, run_policy):
    tree(repo, {"docs/state.md": f"next decision = {NEXT}, as {NEXT} requires.\n"})
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and f"docs/state.md:1: {NEXT}" in output


def test_cannot_run_without_decision_records(repo, run_policy):
    repo.write("docs/plan.md", "x\n")
    repo.commit()
    assert run_policy(SCRIPT, "--root", str(repo.root))[0] == 2


def test_this_repository_passes(run_policy):
    code, output = run_policy(SCRIPT)
    assert code == 0, output
