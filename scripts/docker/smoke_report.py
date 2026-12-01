"""Assemble the smoke test's numbers into one JSON file (P8a.5). Reads ``key<TAB>json`` lines on stdin.

Why separate: bash is good at running containers and bad at building JSON. ``smoke.sh`` collects each step's own JSON
output and this joins them, so ``scripts/ci/collect_p8a5.py`` copies values from one file and nothing is typed twice.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

KEY_LINE = re.compile(r"^([a-z_]+)\t(.*)$")


def parse_records(text: str) -> dict:
    """``{key: parsed JSON}`` from records ``key<TAB>json``.

    A value may span several lines (pretty-printed JSON): a record starts at a line ``key<TAB>...`` and runs to the
    next such line. Text before the first record, or invalid JSON, is an error.
    """
    chunks: list[list[str]] = []
    for number, line in enumerate(text.splitlines(), 1):
        match = KEY_LINE.match(line)
        if match:
            chunks.append([match[1], match[2]])
        elif line.strip():
            if not chunks:
                raise ValueError(f"line {number} is not part of a record: {line[:60]!r}")
            chunks[-1][1] += "\n" + line
    out: dict = {}
    for key, value in chunks:
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"record {key!r} is not valid JSON: {exc}") from exc
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--git-sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        steps = parse_records(sys.stdin.read())
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    document = {
        "image": args.image,
        "git_sha": args.git_sha,
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "flags": "--network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges",
        **steps,
    }
    args.out.write_text(json.dumps(document, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
