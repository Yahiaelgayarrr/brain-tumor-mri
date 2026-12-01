"""Policy (g): the vulnerability-scan ignore file is well formed and every entry is justified (P8a.6, D-023, Brief K7).

Why: the image scan fails the build on a CRITICAL finding that has a fix. The only way past that gate is an entry in
``configs/docker/grype-ignore.yaml``, so the file must never become a silent mute button. This reads it and fails on:

1. a file that is not valid YAML, is not a mapping, or has a key other than ``ignore``; ``ignore`` not a list;
2. an entry that is not a mapping, has a key other than ``id``, ``reason``, ``expires``, or lacks ``id`` or ``reason``;
3. an ``id`` that is not a CVE, GHSA or PYSEC identifier;
4. a ``reason`` that is empty, shorter than 20 characters, or a placeholder (TODO, TBD, n/a, ...);
5. the same ``id`` twice;
6. an ``expires`` date that is not a valid ISO date, or that has passed (an expired entry stops muting; the check
   fails so
   that somebody looks at it again instead of the gate silently coming back).

Pure Python plus PyYAML: no Docker, no network, so it runs in the unit tier and in ``make policy``. It is also the
loader
used by ``scripts/docker/grype_report.py``, so there is one reading of the file.
Run: ``python scripts/ci/policy/policy_grype_ignore.py [--root DIR] [--today YYYY-MM-DD]``.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import policy_common as common
import yaml

NAME = "policy-grype-ignore"
IGNORE_FILE = "configs/docker/grype-ignore.yaml"
ID_PATTERN = re.compile(r"^(CVE-\d{4}-\d{4,}|GHSA(-[0-9a-z]{4}){3}|PYSEC-\d{4}-\d+)$")
ENTRY_KEYS = {"id", "reason", "expires"}
MIN_REASON = 20
PLACEHOLDERS = {"todo", "tbd", "n/a", "na", "none", "fixme", "ignore", "false positive", "wip"}


@dataclass(frozen=True)
class IgnoreEntry:
    """One written exception: what is ignored, why, and until when (``None`` = no expiry)."""

    id: str
    reason: str
    expires: datetime.date | None = None


def normalize_id(ident: str) -> str:
    """One spelling per identifier (CVE, PYSEC upper case; GHSA as GitHub writes it): no miss on case."""
    ident = ident.strip()
    return "GHSA-" + ident[5:].lower() if ident.upper().startswith("GHSA-") else ident.upper()


def _parse_date(value: object) -> datetime.date | None:
    """A YAML date, or an ISO ``YYYY-MM-DD`` string; ``None`` when it is neither."""
    if isinstance(value, datetime.datetime):
        return None  # a time of day has no meaning for an expiry; ask for a plain date
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        try:
            return datetime.date.fromisoformat(value.strip())
        except ValueError:
            return None
    return None


def parse_ignore(text: str, today: datetime.date) -> tuple[list[IgnoreEntry], list[str]]:
    """The valid entries of an ignore file and one line per problem. Entries with a problem are not returned."""
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [], [f"{IGNORE_FILE}: not valid YAML: {str(exc).splitlines()[0]}"]
    if not isinstance(doc, dict):
        return [], [f"{IGNORE_FILE}: must be a mapping with the key 'ignore'"]
    problems = [f"{IGNORE_FILE}: unknown top-level key {k!r} (only 'ignore' is allowed)" for k in doc if k != "ignore"]
    items = doc.get("ignore")
    if items is None:
        items = []  # "ignore:" with nothing after it is an empty list in YAML
    if not isinstance(items, list):
        return [], problems + [f"{IGNORE_FILE}: 'ignore' must be a list"]
    entries: list[IgnoreEntry] = []
    seen: dict[str, int] = {}
    for number, item in enumerate(items, 1):
        where = f"{IGNORE_FILE}: entry {number}"
        if not isinstance(item, dict):
            problems.append(f"{where}: must be a mapping with id and reason")
            continue
        before = len(problems)
        problems += [f"{where}: unknown key {k!r} (allowed: id, reason, expires)" for k in item if k not in ENTRY_KEYS]
        ident = item.get("id")
        reason = item.get("reason")
        if not isinstance(ident, str) or not ID_PATTERN.match(normalize_id(ident)):
            problems.append(
                f"{where}: id {ident!r} is not a CVE-YYYY-NNNN, GHSA-xxxx-xxxx-xxxx or PYSEC-YYYY-N identifier"
            )
            ident = None
        else:
            ident = normalize_id(ident)
            if ident in seen:
                problems.append(f"{where}: id {ident} appears twice (first in entry {seen[ident]})")
            else:
                seen[ident] = number
        if not isinstance(reason, str) or not reason.strip():
            problems.append(f"{where}: has no written reason")
        elif reason.strip().lower().rstrip(".") in PLACEHOLDERS or len(reason.strip()) < MIN_REASON:
            shown = reason.strip()
            problems.append(
                f"{where}: the reason {shown!r} is too short or a placeholder (at least {MIN_REASON} characters)"
            )
        expires = None
        if "expires" in item:
            expires = _parse_date(item["expires"])
            if expires is None:
                problems.append(f"{where}: expires {item['expires']!r} is not a date (YYYY-MM-DD)")
            elif expires < today:
                problems.append(
                    f"{where}: {ident or '?'} expired on {expires.isoformat()}: decide again, then renew or remove it"
                )
        if ident and len(problems) == before:
            entries.append(IgnoreEntry(ident, reason.strip(), expires))
    return entries, problems


def load_ignore(path: Path, today: datetime.date | None = None) -> list[IgnoreEntry]:
    """The entries of ``path``; raises ``ValueError`` listing every problem when the file is not valid."""
    entries, problems = parse_ignore(path.read_text(encoding="utf-8"), today or datetime.date.today())
    if problems:
        raise ValueError("\n".join(problems))
    return entries


def check(root: Path, today: datetime.date) -> tuple[list[str], dict]:
    path = root / IGNORE_FILE
    if not path.is_file():
        raise common.CheckError(f"{IGNORE_FILE} not found in {root}")
    entries, problems = parse_ignore(path.read_text(encoding="utf-8"), today)
    return problems, {"entries": len(entries), "ids": [e.id for e in entries]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=common.REPO_ROOT)
    parser.add_argument("--today", type=datetime.date.fromisoformat, default=None, help="for tests; default: today")
    parser.add_argument("--json", type=Path, help="write a summary here")
    args = parser.parse_args(argv)
    try:
        violations, summary = check(args.root, args.today or datetime.date.today())
    except (common.CheckError, OSError) as exc:
        return common.cannot_run(NAME, exc)
    print(f"{NAME}: {summary['entries']} valid ignore entries")
    return common.finish(NAME, violations, summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
