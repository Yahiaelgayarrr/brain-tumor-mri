"""Policy (d): claims integrity (D-022 item 3d; D-017).

Why: every reported number must trace to a JSON file, and every file a document cites must exist. Two existing checks do
this: ``tests/test_results_md.py`` and ``btmri.report.check_docs`` in strict mode. A clean runner has no ``data/``, so
some cited paths cannot exist there. Those are not skipped silently: they are listed one by one, with a reason, in
``configs/policy/local_only_paths.yaml``; a missing path that matches is reported as "local-only, not checked here", any
other missing path fails, and an entry that git does not ignore fails (it could then be committed, so it is not
local-only). Where the file exists it is checked as before. ``check_docs`` itself is unchanged; nothing is written to
``reports/``.

Run: ``python scripts/ci/policy/policy_claims.py`` (``make policy``).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path

import policy_common as common
import yaml

from btmri.report import check_docs

NAME = "policy-claims"
LOCAL_ONLY = "configs/policy/local_only_paths.yaml"
RESULTS_TEST = "tests/test_results_md.py"
BARE_NAME_DIR = "data/processed"  # where check_docs looks up a file name without a folder that is not under reports/


def load_local_only(path: Path) -> list[dict]:
    if not path.is_file():
        raise common.CheckError(f"local-only list not found: {path}")
    entries = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("paths") or []
    for entry in entries:
        if not entry.get("glob") or not str(entry.get("reason") or "").strip():
            raise common.CheckError(f"every local-only entry needs a glob and a reason: {entry}")
    return entries


def not_ignored(root: Path, globs: list[str]) -> list[str]:
    """Entries that git would not ignore (a tracked path counts as not ignored)."""
    out = []
    for glob in globs:
        done = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "--", glob], capture_output=True)
        if done.returncode == 1:
            out.append(glob)
        elif done.returncode != 0:
            raise common.CheckError(f"git check-ignore failed for {glob}")
    return out


def split_missing(missing: list[str], globs: list[str]) -> tuple[list[str], list[str]]:
    """``(local-only, other)`` of check_docs' ``"<document>: <name>"`` lines."""
    local, other = [], []
    for item in missing:
        name = item.split(": ", 1)[1].rstrip("/")
        path = name if "/" in name else f"{BARE_NAME_DIR}/{name}"
        (local if any(fnmatchcase(path, g) for g in globs) else other).append(item)
    return local, other


def run_results_test(root: Path, test: str) -> tuple[list[str], str]:
    """``(violations, last line of the pytest output)`` of the RESULTS.md <-> JSON test."""
    if not (root / test).is_file():
        return [f"{test}: the RESULTS.md test is missing"], ""
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test]
    done = subprocess.run(command, cwd=root, capture_output=True, text=True)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    if done.returncode == 0:
        return [], last
    failed = [ln for ln in done.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))]
    return [f"{test}: {line}" for line in failed or [f"pytest exit {done.returncode}: {last}"]], last


def check(root: Path, local_only: str = LOCAL_ONLY, results_test: str = RESULTS_TEST) -> tuple[list[str], dict]:
    entries = load_local_only(root / local_only)
    globs = [e["glob"] for e in entries]
    violations = [f"{local_only}: {g} is not git-ignored, so it is not local-only" for g in not_ignored(root, globs)]

    test_problems, test_line = run_results_test(root, results_test)
    violations += test_problems

    result = check_docs.check(root, strict=True)
    local, other = split_missing(result["missing"]["paths"], globs)
    violations += [f"check_docs: missing path: {item}" for item in other]
    for kind, items in result["missing"].items():
        if kind != "paths":
            violations += [f"check_docs: {kind}: {item}" for item in items]
    violations += [f"check_docs: pending: {item}" for item in result["pending"]]
    summary = {
        "results_test": test_line,
        "checked": result["checked"],
        "local_only_entries": len(entries),
        "local_only_not_checked": len(local),
        "local_only_list": local,
    }
    return violations, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=common.REPO_ROOT)
    parser.add_argument("--local-only", default=LOCAL_ONLY, help="path relative to --root")
    parser.add_argument("--results-test", default=RESULTS_TEST, help="path relative to --root")
    parser.add_argument("--json", type=Path, help="write a summary here")
    args = parser.parse_args(argv)
    try:
        violations, summary = check(args.root, args.local_only, args.results_test)
    except (common.CheckError, OSError, ValueError, yaml.YAMLError) as exc:
        return common.cannot_run(NAME, exc)
    print(f"{NAME}: RESULTS.md test: {summary['results_test']}")
    print(f"{NAME}: check_docs strict, checked {summary['checked']}")
    print(f"{NAME}: local-only, not checked here ({summary['local_only_not_checked']})")
    for item in summary["local_only_list"]:
        print(f"  - {item}")
    return common.finish(NAME, violations, summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
