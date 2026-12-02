"""The guard in front of a release build: the git tag must be ``v`` + the package version (P8a.6, D-023, Brief K7/K8).

Why: a tag ``v1.1.0`` pushes the image tags ``1.1.0``, ``1.1`` and ``latest`` and creates a GitHub Release. If
``pyproject.toml`` still says 1.0.0 the image would carry a version label that disagrees with its own tag. The guard
fails early (before the 4-minute build), with a message that says what to change. It also requires the release notes
``docs/release/RELEASE_NOTES_<tag>.md`` to exist, so that the release job cannot fail after the image was pushed.

Only plain ``X.Y.Z`` versions are released (no pre-release suffixes: ``latest`` would otherwise point at one).
Standard library only. Run: ``python scripts/ci/check_release_tag.py --ref-type tag --ref-name v1.1.0``.
Exit 0: nothing to check (not a tag) or the tag is right; 1: wrong tag; 2: cannot read the inputs.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VERSION = re.compile(r"^\d+\.\d+\.\d+$")


def package_version(root: Path) -> str:
    """``[project] version`` of ``pyproject.toml``."""
    return str(tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])


def problems(ref_type: str, ref_name: str, version: str, notes_exist: bool) -> list[str]:
    """One line per reason the tag cannot be released; empty for a branch run or a correct tag."""
    if ref_type != "tag":
        return []
    out: list[str] = []
    if not VERSION.match(version):
        out.append(f"pyproject.toml version {version!r} is not a plain X.Y.Z version; only those are released")
    if ref_name != f"v{version}":
        out.append(
            f"the tag {ref_name!r} does not equal 'v' + the pyproject.toml version ({'v' + version!r}). "
            f"Bump the version (and merge it) before tagging, or tag v{version}."
        )
    if not notes_exist:
        out.append(f"docs/release/RELEASE_NOTES_{ref_name}.md does not exist; the release needs its notes")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref-type", required=True, help="github.ref_type: branch or tag")
    parser.add_argument("--ref-name", required=True, help="github.ref_name")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        version = package_version(args.root)
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        print(f"check_release_tag: CANNOT READ pyproject.toml: {exc}", file=sys.stderr)
        return 2
    notes = args.root / "docs" / "release" / f"RELEASE_NOTES_{args.ref_name}.md"
    found = problems(args.ref_type, args.ref_name, version, notes.is_file())
    for line in found:
        print(f"check_release_tag: FAIL: {line}")
    if not found:
        what = (
            f"tag {args.ref_name} matches version {version}"
            if args.ref_type == "tag"
            else f"{args.ref_type}: no tag to check"
        )
        print(f"check_release_tag: OK ({what})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
