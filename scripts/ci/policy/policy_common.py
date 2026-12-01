"""Shared helpers of the policy checks (D-022 item 3).

Why: the five checks must behave the same way, so that a red CI job reads the same whatever broke: every violation is
one line, a JSON summary can be written for the metrics file, and the exit status is 0 (pass), 1 (violation) or 2 (the
check could not run, which must never look like a pass).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PASS, VIOLATION, CANNOT_RUN = 0, 1, 2


class CheckError(RuntimeError):
    """The check could not run (missing tool or file, unreadable input)."""


def git_bytes(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    """Output of one git command in ``root``."""
    try:
        done = subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True, check=True)
    except FileNotFoundError as exc:
        raise CheckError("git is not installed") from exc
    except subprocess.CalledProcessError as exc:
        raise CheckError(f"git {args[0]} failed: {exc.stderr.decode(errors='replace').strip()}") from exc
    return done.stdout


def tracked_files(root: Path) -> list[str]:
    """Repository-relative paths of every git-tracked file."""
    return [p for p in git_bytes(root, "ls-files", "-z").decode("utf-8").split("\0") if p]


def read_text(path: Path) -> str | None:
    """The file as text; None for a binary file or a tracked path that is not a regular file."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def finish(name: str, violations: list[str], summary: dict, json_path: Path | None) -> int:
    """Print the outcome of one check, optionally save it, and return the exit status."""
    for line in violations:
        print(f"{name}: FAIL: {line}")
    print(f"{name}: {'PASS' if not violations else f'{len(violations)} violation(s)'}")
    if json_path is not None:
        record = {"check": name, "pass": not violations, "n_violations": len(violations), **summary}
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return VIOLATION if violations else PASS


def cannot_run(name: str, exc: Exception) -> int:
    print(f"{name}: CANNOT RUN: {exc}", file=sys.stderr)
    return CANNOT_RUN
