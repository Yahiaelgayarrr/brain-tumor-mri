"""Policy (a), L1 test-isolation lint: it fails on a new, an extra and a stale reference."""

from __future__ import annotations

import policy_l1
import pytest
import yaml

SCRIPT = "policy_l1.py"
READ_TEST_LIST = 'rows = read("data/processed/internal_test.csv")\n'


def entry(file: str, pattern: str, count: int, category: str = "audit", reason: str = "made-up entry") -> dict:
    return {"file": file, "pattern": pattern, "count": count, "category": category, "reason": reason}


def tree(repo, files: dict[str, str], entries: list[dict]) -> None:
    repo.write(policy_l1.ALLOWLIST, yaml.safe_dump({"entries": entries}))
    for name, content in files.items():
        repo.write(name, content)
    repo.commit()


#: one reading of a test list is both a file-name reference and a split-name reference
ALLOWED_ONCE = [entry("src/audit.py", "internal_test_csv", 1), entry("src/audit.py", "split_name", 1)]


def test_passes_on_a_clean_tree(repo, run_policy):
    tree(repo, {"src/train.py": "x = 1\n"}, [])
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 0 and "policy-l1: PASS" in output


def test_passes_when_every_reference_is_allowed(repo, run_policy):
    tree(repo, {"src/audit.py": READ_TEST_LIST}, ALLOWED_ONCE)
    assert run_policy(SCRIPT, "--root", str(repo.root))[0] == 0


def test_fails_on_a_new_reference(repo, run_policy):
    tree(repo, {"src/audit.py": READ_TEST_LIST, "src/train.py": READ_TEST_LIST}, ALLOWED_ONCE)
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and "src/train.py:1: new test-set reference [internal_test_csv]" in output


def test_fails_when_an_allowlisted_file_gains_a_reference(repo, run_policy):
    tree(repo, {"src/audit.py": READ_TEST_LIST * 2}, ALLOWED_ONCE)
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and "[internal_test_csv] found 2 times, the allowlist allows 1" in output


@pytest.mark.parametrize("content", ["x = 1\n", None], ids=["reference removed", "file deleted"])
def test_fails_on_a_stale_entry_and_says_to_shrink(repo, run_policy, content):
    tree(repo, {} if content is None else {"src/audit.py": content}, ALLOWED_ONCE)
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and "stale entry [internal_test_csv]: allows 1, found 0; shrink the allowlist" in output


@pytest.mark.parametrize(
    "broken, message",
    [({"category": "training"}, "is not one of"), ({"reason": " "}, "no written reason"), ({"count": 0}, "positive")],
)
def test_fails_on_an_entry_without_category_reason_or_count(repo, run_policy, broken, message):
    tree(repo, {"src/audit.py": READ_TEST_LIST}, [ALLOWED_ONCE[0] | broken, ALLOWED_ONCE[1]])
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and message in output


def test_cannot_run_without_an_allowlist(repo, run_policy):
    repo.write("src/train.py", "x = 1\n")
    repo.commit()
    assert run_policy(SCRIPT, "--root", str(repo.root))[0] == 2


def test_documents_are_not_scanned(repo, run_policy):
    tree(repo, {"docs/results.md": READ_TEST_LIST}, [])
    assert run_policy(SCRIPT, "--root", str(repo.root))[0] == 0


EXAMPLES = {
    "internal_test_csv": ['p = "internal_test.csv"'],
    "clean_test_list": ['p = "clean_test_t1.csv"', 'p = f"clean_test_t{tier}.csv"'],
    "final_flag": ["python -m btmri.eval --final", "python -m btmri.eval --fin"],
    "final_unlock": ["load(final=True)", "load(final=args.final)", "def f(final: bool = True):"],
    "positional_unlock": ["rows = runner.load_rows(split, fold, True)", "ds = make_seg_dataset(rows, cfg, final)"],
    "test_loader": ["rows = load_official_test(True)", 'fn = f"load_{name}_test"'],
    "split_name": ['split = "internal_test"', 'if s == "official":', "run --split external"],
    "test_split_constant": ["for s in gate.TEST_SPLITS:"],
    "test_literal": ['rows = meta[meta.split == "test"]', 'for s in ("train", "test"):'],
    "not_train": ['rows = meta[meta.split != "train"]', 'rows = meta[meta["split"].ne("train")]'],
    "split_yaml": ["split: test"],
    "test_stage": ["probes --stage test", "probes --official-test-audit"],
    "official_raw": ['p = root / "classification_task" / "test"', "brisc2025_test_00001_gl_ax_t1.jpg"],
}


def test_every_pattern_has_an_example():
    assert set(EXAMPLES) == set(policy_l1.PATTERNS)


@pytest.mark.parametrize("pattern, line", [(p, ln) for p, lines in EXAMPLES.items() for ln in lines])
def test_pattern_matches_its_example(pattern, line):
    assert policy_l1.COMPILED[pattern].search(line)


@pytest.mark.parametrize(
    "pattern, line",
    [
        ("final_unlock", "load(final=False)"),
        ("final_unlock", "final = summaries[name]"),
        ("final_flag", "tool --final-report"),
        ("test_loader", "load_folds()"),
        ("positional_unlock", "def load_rows(split, fold, final):"),
        ("positional_unlock", 'rows = runner.load_rows("val", fold, False)'),
        ("not_train", 'rows = meta[meta.split == "train"]'),
    ],
)
def test_pattern_ignores_what_is_not_a_test_reference(pattern, line):
    assert not policy_l1.COMPILED[pattern].search(line)


def test_this_repository_passes(run_policy):
    code, output = run_policy(SCRIPT)
    assert code == 0, output
