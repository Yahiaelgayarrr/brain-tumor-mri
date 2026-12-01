"""Policy (a): L1 test-isolation lint (D-022 item 3a; CLAUDE.md L1; D-018, D-019).

Why: a test set stays a test set only if no new code reaches it. Every place that can name, list, load or unlock test
rows is counted in git-tracked code and compared with ``configs/policy/l1_allowlist.yaml``: one entry per (file,
pattern), with the exact count, a category and a reason. A new reference, one more reference, or a stale entry fails.

The lint reads text, not behaviour. It cannot see a test split whose name is assembled from pieces at run time, and it
cannot see one allowed reference being replaced by another in the same file; code review and the leakage tests
(``tests/test_p2_leakage.py``) cover those. Scanned: ``*.py, *.sh, *.yaml, *.yml, *.toml, *.ipynb`` and ``Makefile``;
documents are not (they report results). The only file skipped is the allowlist itself.

Run: ``python scripts/ci/policy/policy_l1.py`` (``make policy``).
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

import policy_common as common
import yaml

NAME = "policy-l1"
ALLOWLIST = "configs/policy/l1_allowlist.yaml"
SUFFIXES = (".py", ".sh", ".yaml", ".yml", ".toml", ".ipynb")
CATEGORIES = ("split creation", "audit", "eval gate (btmri.eval)", "report", "isolation test", "claims check")

#: pattern id -> regular expression. Starts from the P8a.1 audit 7b (file names, --final, guarded loaders, split names,
#: the raw split column) and adds the other ways to reach test rows: unlocking by keyword or position, TEST_SPLITS,
#: "!= train", raw paths.
PATTERNS = {
    "internal_test_csv": r"internal_test\.csv",
    "clean_test_list": r"clean_test_(?:t(?:[12]|\{)|\{)",
    # argparse accepts unambiguous abbreviations of a flag, so the shorter spellings count too
    "final_flag": r"--fin(?:al?)?(?![\w-])",
    # the formatter writes a keyword argument without spaces, an assignment with them
    "final_unlock": r"""\bfinal=(?!False\b)(?!=)[A-Za-z_]|\bfinal\s*:\s*bool\s*=\s*True\b|["']final["']\s*:\s*True\b""",
    # the evaluation dispatchers take the same flag by position; a call is free only if it passes False
    "positional_unlock": (
        r"(?<!def )\b(?:load_rows|make_dataset|make_image_dataset|make_seg_dataset|make_counterfactual_dataset)"
        r"\((?![^\n]*\bFalse\))"
    ),
    "test_loader": r"\bload_(?:\w+|\{[^}]*\})_test\b",
    "split_name": (
        r"(?<![A-Za-z0-9])(?:internal_test|official_test|clean_t1|clean_t2)(?![A-Za-z0-9])"
        r"""|["'](?:official|external)["']|--split[ =](?:official|external)\b"""
    ),
    "test_split_constant": r"\bTEST_SPLITS\b",
    "test_literal": r"""["']test["']""",
    "not_train": r"""split\w*["'\]\)]*\s*!=\s*["']train["']|\.ne\(\s*["']train["']\s*\)""",
    "split_yaml": r"\bsplits?\s*:\s*\[?[^#\n]{0,60}\btest\b",
    "test_stage": r"--official-test-audit|--stage[ =]test(?![\w])",
    "official_raw": r"(?:classification_task|segmentation_task)\W{1,12}test\b|brisc2025_test_",
}
COMPILED = {name: re.compile(rx) for name, rx in PATTERNS.items()}


def scanned_files(root: Path, allowlist: str = ALLOWLIST) -> list[str]:
    """Tracked code and configuration files, without the allowlist (it names every pattern it allows)."""
    files = common.tracked_files(root)
    return [f for f in files if (f.endswith(SUFFIXES) or Path(f).name == "Makefile") and f != allowlist]


def find_references(root: Path, allowlist: str = ALLOWLIST) -> dict[tuple[str, str], list[int]]:
    """``(file, pattern) -> line numbers``, one number per occurrence."""
    found: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for name in scanned_files(root, allowlist):
        text = common.read_text(root / name)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for pattern, rx in COMPILED.items():
                found[name, pattern] += [number] * len(rx.findall(line))
    return {key: lines for key, lines in found.items() if lines}


def load_allowlist(path: Path) -> tuple[dict[tuple[str, str], dict], list[str]]:
    """``(entries by (file, pattern), problems of the list itself)``."""
    if not path.is_file():
        raise common.CheckError(f"allowlist not found: {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries: dict[tuple[str, str], dict] = {}
    problems = []
    for entry in document.get("entries") or []:
        key = (entry.get("file"), entry.get("pattern"))
        where = f"allowlist entry {key[0]} [{key[1]}]"
        if key in entries:
            problems.append(f"{where}: listed twice")
        if key[1] not in PATTERNS:
            problems.append(f"{where}: unknown pattern")
        if entry.get("category") not in CATEGORIES:
            problems.append(f"{where}: category {entry.get('category')!r} is not one of {', '.join(CATEGORIES)}")
        if not str(entry.get("reason") or "").strip():
            problems.append(f"{where}: no written reason")
        if not isinstance(entry.get("count"), int) or entry["count"] < 1:
            problems.append(f"{where}: count must be a positive integer")
            continue
        entries[key] = entry
    return entries, problems


def compare(found: dict[tuple[str, str], list[int]], allowed: dict[tuple[str, str], dict]) -> list[str]:
    """One line per difference between the references in the tree and the allowlist."""
    problems = []
    for (name, pattern), lines in sorted(found.items()):
        entry = allowed.get((name, pattern))
        at = ",".join(str(n) for n in sorted(set(lines)))
        if entry is None:
            problems.append(f"{name}:{at}: new test-set reference [{pattern}], not in the allowlist")
        elif len(lines) > entry["count"]:
            problems.append(
                f"{name}:{at}: [{pattern}] found {len(lines)} times, the allowlist allows {entry['count']} "
                "(more references need Director approval)"
            )
    for (name, pattern), entry in sorted(allowed.items()):
        n = len(found.get((name, pattern), []))
        if n < entry["count"]:
            problems.append(
                f"{name}: stale entry [{pattern}]: allows {entry['count']}, found {n}; shrink the allowlist to match"
            )
    return problems


def check(root: Path, allowlist: str = ALLOWLIST) -> tuple[list[str], dict]:
    allowed, problems = load_allowlist(root / allowlist)
    found = find_references(root, allowlist)
    entries = collections.Counter(e.get("category") for e in allowed.values())
    occurrences: collections.Counter = collections.Counter()
    for entry in allowed.values():
        occurrences[entry.get("category")] += entry["count"]
    summary = {
        "files_scanned": len(scanned_files(root, allowlist)),
        "references_found": sum(len(v) for v in found.values()),
        "files_with_references": len({name for name, _ in found}),
        "allowlist_entries": len(allowed),
        "entries_by_category": dict(sorted(entries.items())),
        "occurrences_by_category": dict(sorted(occurrences.items())),
        "patterns": PATTERNS,
    }
    return problems + compare(found, allowed), summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=common.REPO_ROOT)
    parser.add_argument("--allowlist", default=ALLOWLIST, help="path relative to --root")
    parser.add_argument("--json", type=Path, help="write a summary here")
    args = parser.parse_args(argv)
    try:
        violations, summary = check(args.root, args.allowlist)
    except (common.CheckError, OSError, yaml.YAMLError) as exc:
        return common.cannot_run(NAME, exc)
    print(
        f"{NAME}: {summary['files_scanned']} files scanned, {summary['references_found']} references in "
        f"{summary['files_with_references']} files, {summary['allowlist_entries']} allowlist entries "
        f"{summary['entries_by_category']}"
    )
    return common.finish(NAME, violations, summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
