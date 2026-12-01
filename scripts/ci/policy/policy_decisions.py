"""Policy (e): decision references (D-022 item 3e).

Why: code and documents justify themselves by citing a decision record. A citation of a record that does not exist is a
justification nobody can check, so every ``D-`` followed by three digits in a tracked text file must be a heading of
``docs/02_DECISIONS.md``.

One narrow exception: the planning documents announce the number the next record will get, in the words
"next decision = <ID>". That names a record not yet written and justifies nothing. It is accepted only in those words
and only for the number right after the highest record; each accepted one is printed.

Run: ``python scripts/ci/policy/policy_decisions.py`` (``make policy``).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import policy_common as common

NAME = "policy-decisions"
DECISIONS = "docs/02_DECISIONS.md"
HEADING = re.compile(r"^#{2,4}\s+(D-\d{3})\b", re.M)
CITATION = re.compile(r"(?<![A-Za-z0-9-])D-\d{3}(?![A-Za-z0-9])")
RESERVATION = re.compile(r"next decision\s*=\s*\**(D-\d{3})(?![A-Za-z0-9])", re.I)


def defined_ids(root: Path) -> set[str]:
    path = root / DECISIONS
    ids = set(HEADING.findall(path.read_text(encoding="utf-8"))) if path.is_file() else set()
    if not ids:
        raise common.CheckError(f"no decision headings found in {DECISIONS}")
    return ids


def check(root: Path) -> tuple[list[str], dict]:
    known = defined_ids(root)
    upcoming = f"D-{max(int(i[2:]) for i in known) + 1:03d}"
    violations, reserved, cited, n_files = [], [], 0, 0
    for name in common.tracked_files(root):
        text = common.read_text(root / name)
        if text is None:
            continue
        n_files += 1
        for number, line in enumerate(text.splitlines(), 1):
            allowed = {m.start(1) for m in RESERVATION.finditer(line) if m[1] == upcoming}
            for match in CITATION.finditer(line):
                if match.start() in allowed:
                    reserved.append(f"{name}:{number}")
                    continue
                cited += 1
                if match[0] not in known:
                    violations.append(f"{name}:{number}: {match[0]} is cited but has no heading in {DECISIONS}")
    summary = {
        "decisions_defined": len(known),
        "text_files_scanned": n_files,
        "citations": cited,
        "next_number_reservations": reserved,
    }
    return violations, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=common.REPO_ROOT)
    parser.add_argument("--json", type=Path, help="write a summary here")
    args = parser.parse_args(argv)
    try:
        violations, summary = check(args.root)
    except (common.CheckError, OSError) as exc:
        return common.cannot_run(NAME, exc)
    print(
        f"{NAME}: {summary['citations']} citations in {summary['text_files_scanned']} text files, "
        f"{summary['decisions_defined']} decisions defined"
    )
    for place in summary["next_number_reservations"]:
        print(f"{NAME}: next-number reservation accepted at {place}")
    return common.finish(NAME, violations, summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
