"""Policy (g): the scan ignore file is well formed and every entry is narrow and justified (P8a.6, D-023, K7).

Why: the image scan fails the build on a CRITICAL finding that has a fix. The only way past that gate is an entry in
``configs/docker/grype-ignore.yaml``, so the file must never become a silent mute button. This reads it and fails on:

1. a file that is not valid YAML, is not a mapping, or has a key other than ``ignore``; ``ignore`` not a list;
2. an entry that is not a mapping, has a key other than ``id``, ``package``, ``version``, ``location``, ``reason``,
   ``expires``, or lacks one of them (an entry is **narrow**: one finding id, one package, one version, one place);
3. an ``id`` that is not a CVE, GHSA or PYSEC identifier; a ``package`` or ``version`` that is empty or has a wildcard;
4. a ``location`` that is not an absolute glob with a literal prefix of at least three folders (``/*`` or ``*`` would
   cover the whole image);
5. a ``reason`` that is empty, shorter than 20 characters, or a placeholder (TODO, TBD, n/a, ...);
6. the same ``id`` + ``package`` + ``version`` + ``location`` twice (the same ``id`` for a different place is fine);
7. an ``expires`` date that is missing, not a valid ISO date, or more than 90 days after today (an exception
   is for weeks, not for ever).

**An expired date is not a violation here.** This check runs in the required ``policy`` job, which must never turn
``main`` red because the calendar moved. The expiry is enforced where it matters, in the scan gate
(``scripts/docker/grype_report.py``): an expired entry is treated as not ignored and the scan goes red there.

Pure Python plus PyYAML: no Docker, no network, so it runs in the unit tier and in ``make policy``. It is also the
loader used by ``scripts/docker/grype_report.py``, so there is one reading of the file.
Run: ``python scripts/ci/policy/policy_grype_ignore.py [--root DIR] [--today YYYY-MM-DD]``.
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import policy_common as common
import yaml

NAME = "policy-grype-ignore"
IGNORE_FILE = "configs/docker/grype-ignore.yaml"
ID_PATTERN = re.compile(r"^(CVE-\d{4}-\d{4,}|GHSA(-[0-9a-z]{4}){3}|PYSEC-\d{4}-\d+)$")
ENTRY_KEYS = ("id", "package", "version", "location", "reason", "expires")
MIN_REASON = 20
MAX_DAYS = 90
MIN_LITERAL_FOLDERS = 3
PLACEHOLDERS = {"todo", "tbd", "n/a", "na", "none", "fixme", "ignore", "false positive", "wip"}
WILDCARDS = set("*?[")


@dataclass(frozen=True)
class IgnoreEntry:
    """One written exception: which finding, in which package version and place, why, and until when."""

    id: str
    package: str
    version: str
    location: str
    reason: str
    expires: datetime.date

    def expired(self, today: datetime.date) -> bool:
        """True from the day after ``expires``; an expired entry no longer mutes anything."""
        return today > self.expires

    def covers(self, ids: list[str], package: str, version: str, locations: list[str]) -> bool:
        """The finding is exactly what this entry names: id, package, version, and every location inside the glob."""
        return (
            self.id in ids
            and self.package == package
            and self.version == version
            and bool(locations)
            and all(fnmatch.fnmatchcase(loc, self.location) for loc in locations)
        )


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


def _plain(value: object, what: str, where: str, problems: list[str]) -> str | None:
    """A non-empty string without wildcards (package and version name one thing)."""
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{where}: {what} is missing or empty")
    elif WILDCARDS & set(value):
        problems.append(f"{where}: {what} {value!r} must not contain a wildcard (entries are narrow)")
    else:
        return value.strip()
    return None


def _location(value: object, where: str, problems: list[str]) -> str | None:
    """An absolute glob whose literal start names at least three folders."""
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{where}: location is missing or empty")
        return None
    glob = value.strip()
    literal = re.split(r"[*?\[]", glob, maxsplit=1)[0]
    folders = [part for part in literal.split("/")[:-1] if part] if "/" in literal else []
    if not glob.startswith("/") or len(folders) < MIN_LITERAL_FOLDERS:
        problems.append(
            f"{where}: location {glob!r} is too broad: an absolute glob whose fixed start names at least "
            f"{MIN_LITERAL_FOLDERS} folders (for example /opt/venv/lib/.../some.libs/*)"
        )
        return None
    return glob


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
    seen: dict[tuple[str, str, str, str], int] = {}
    for number, item in enumerate(items, 1):
        where = f"{IGNORE_FILE}: entry {number}"
        if not isinstance(item, dict):
            problems.append(f"{where}: must be a mapping with {', '.join(ENTRY_KEYS)}")
            continue
        before = len(problems)
        problems += [
            f"{where}: unknown key {k!r} (allowed: {', '.join(ENTRY_KEYS)})" for k in item if k not in ENTRY_KEYS
        ]
        ident = item.get("id")
        if not isinstance(ident, str) or not ID_PATTERN.match(normalize_id(ident)):
            problems.append(
                f"{where}: id {ident!r} is not a CVE-YYYY-NNNN, GHSA-xxxx-xxxx-xxxx or PYSEC-YYYY-N identifier"
            )
            ident = None
        else:
            ident = normalize_id(ident)
        package = _plain(item.get("package"), "package", where, problems)
        version = _plain(item.get("version"), "version", where, problems)
        location = _location(item.get("location"), where, problems)
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            problems.append(f"{where}: has no written reason")
        elif reason.strip().lower().rstrip(".") in PLACEHOLDERS or len(reason.strip()) < MIN_REASON:
            shown = reason.strip()
            problems.append(
                f"{where}: the reason {shown!r} is too short or a placeholder (at least {MIN_REASON} characters)"
            )
        expires = _parse_date(item.get("expires")) if "expires" in item else None
        if "expires" not in item:
            problems.append(f"{where}: has no expires date (YYYY-MM-DD, at most {MAX_DAYS} days from today)")
        elif expires is None:
            problems.append(f"{where}: expires {item['expires']!r} is not a date (YYYY-MM-DD)")
        elif expires > today + datetime.timedelta(days=MAX_DAYS):
            problems.append(
                f"{where}: expires {expires.isoformat()} is more than {MAX_DAYS} days away; renew it in steps"
            )
        if ident and package and version and location:
            key = (ident, package, version, location)
            if key in seen:
                problems.append(
                    f"{where}: {ident} for the same package, version and location appears twice (entry {seen[key]})"
                )
            else:
                seen[key] = number
        if len(problems) == before and ident and package and version and location and expires:
            entries.append(IgnoreEntry(ident, package, version, location, reason.strip(), expires))
    return entries, problems


def load_ignore(path: Path, today: datetime.date | None = None) -> list[IgnoreEntry]:
    """The entries of ``path`` (expired ones included: the caller decides); ``ValueError`` on a format problem."""
    entries, problems = parse_ignore(path.read_text(encoding="utf-8"), today or datetime.date.today())
    if problems:
        raise ValueError("\n".join(problems))
    return entries


def check(root: Path, today: datetime.date) -> tuple[list[str], dict]:
    path = root / IGNORE_FILE
    if not path.is_file():
        raise common.CheckError(f"{IGNORE_FILE} not found in {root}")
    entries, problems = parse_ignore(path.read_text(encoding="utf-8"), today)
    return problems, {
        "entries": len(entries),
        "ids": [e.id for e in entries],
        "expires": sorted({e.expires.isoformat() for e in entries}),
    }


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
