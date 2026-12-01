"""Which image tags does this ref push? (P8a.6, D-023, Brief K7)

* push to ``main``        -> ``edge`` and ``sha-<first 7 of the commit>``
* tag ``vX.Y.Z``          -> ``X.Y.Z``, ``X.Y`` and ``latest``
* anything else           -> an error: a pull request or a branch never pushes an image

The image name is ``ghcr.io/<owner>/<repo>`` in lower case (GHCR refuses upper case), built from ``GITHUB_REPOSITORY``,
so nothing is typed twice. Standard library only. With ``--github-output FILE`` the result is also appended to the
step-output file of a workflow (``image`` and a multi-line ``tags``).
Run: ``python scripts/ci/docker_tags.py --repository Owner/Repo --ref-type branch --ref-name main --sha <sha>``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def image_name(repository: str) -> str:
    """``ghcr.io/owner/repo`` in lower case."""
    if not REPOSITORY.match(repository):
        raise ValueError(f"not an owner/repo name: {repository!r}")
    return f"ghcr.io/{repository.lower()}"


def tag_names(ref_type: str, ref_name: str, sha: str) -> list[str]:
    """The tags (without the image name) that a push of this ref publishes."""
    if ref_type == "branch" and ref_name == "main":
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError(f"not a full commit sha: {sha!r}")
        return ["edge", f"sha-{sha[:7]}"]
    if ref_type == "tag":
        match = TAG.match(ref_name)
        if not match:
            raise ValueError(f"the tag {ref_name!r} is not vX.Y.Z; nothing is pushed for it")
        major, minor, patch = match.groups()
        return [f"{major}.{minor}.{patch}", f"{major}.{minor}", "latest"]
    raise ValueError(f"{ref_type} {ref_name!r} does not push an image (only main and vX.Y.Z tags do)")


def full_tags(repository: str, ref_type: str, ref_name: str, sha: str) -> list[str]:
    image = image_name(repository)
    return [f"{image}:{t}" for t in tag_names(ref_type, ref_name, sha)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository", required=True, help="GITHUB_REPOSITORY, Owner/Repo")
    parser.add_argument("--ref-type", required=True)
    parser.add_argument("--ref-name", required=True)
    parser.add_argument("--sha", default="", help="the full commit sha (needed for a branch, not for a tag)")
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)
    try:
        image = image_name(args.repository)
        tags = full_tags(args.repository, args.ref_type, args.ref_name, args.sha)
    except ValueError as exc:
        print(f"docker_tags: {exc}", file=sys.stderr)
        return 1
    print("\n".join(tags))
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as out:
            out.write(f"image={image}\ntags<<EOF_TAGS\n" + "\n".join(tags) + "\nEOF_TAGS\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
