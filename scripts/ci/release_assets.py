"""Assets of the container release (P8a.6, D-023, Brief K7/K8): SBOM, pull/run lines, release body.

Three small commands, so that the workflows contain no logic of their own and each piece is unit-tested:

* ``sbom``   read ``docker buildx imagetools inspect IMAGE@DIGEST --format '{{ json .SBOM }}'`` on stdin and write the
             SPDX JSON document of the ``linux/amd64`` image. Fails if there is none (no ``sbom: true`` at push).
* ``lines``  the markdown that tells a user how to pull the image by digest, run it with the hardening flags, inspect it
             and verify its attestation.
* ``body``   the release body: the notes file ``docs/release/RELEASE_NOTES_<tag>.md`` (must exist) + the lines above.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
PLATFORM = "linux/amd64"
#: the flags the image is designed for and the smoke test runs with (docs/DOCKER.md)
RUN_FLAGS = "--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges"


def extract_spdx(imagetools_json: str) -> dict:
    """The SPDX document of the amd64 image from the ``.SBOM`` field of ``imagetools inspect``.

    Shape (checked on a public image with attestations): ``{"linux/amd64": {"SPDX": {...}}}``; for a single-platform
    image BuildKit may print ``{"SPDX": {...}}`` directly, which is accepted too.
    """
    try:
        data = json.loads(imagetools_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"the SBOM output is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("the image has no SBOM (was it pushed with sbom: true?)")
    block = data.get(PLATFORM, data)
    spdx = block.get("SPDX") if isinstance(block, dict) else None
    if not isinstance(spdx, dict) or "spdxVersion" not in spdx or "packages" not in spdx:
        raise ValueError(f"no SPDX document for {PLATFORM} in the SBOM output")
    return spdx


def pull_run_lines(image: str, digest: str, tags: list[str], repository: str) -> str:
    """Markdown: pull by digest, run with the K2 flags (and without network), inspect, verify the attestation."""
    if not DIGEST.match(digest):
        raise ValueError(f"not an image digest: {digest!r}")
    ref = f"{image}@{digest}"
    shown = ", ".join(f"`{image}:{t}`" for t in tags) if tags else "(none)"
    return "\n".join(
        [
            "## Container image",
            "",
            f"Digest: `{digest}`  ",
            f"Tags: {shown}",
            "",
            "Always pull by digest when you need exactly this build:",
            "",
            "```bash",
            f"docker pull {ref}",
            f"docker run --rm {RUN_FLAGS} -p 127.0.0.1:8501:8501 {ref}   # the app on http://localhost:8501",
            f"docker run --rm --network none {RUN_FLAGS} {ref} btmri about          # no network at all",
            "```",
            "",
            "Check what you pulled:",
            "",
            "```bash",
            f"docker buildx imagetools inspect {ref}",
            f"gh attestation verify oci://{ref} -R {repository}",
            "```",
            "",
            "Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions.",
            "",
        ]
    )


def release_body(root: Path, tag: str, image: str, digest: str, tags: list[str], repository: str) -> str:
    """Notes file + image section. Raises ``FileNotFoundError`` with the path if the notes are missing."""
    notes = root / "docs" / "release" / f"RELEASE_NOTES_{tag}.md"
    if not notes.is_file():
        raise FileNotFoundError(f"release notes missing: docs/release/RELEASE_NOTES_{tag}.md")
    return notes.read_text(encoding="utf-8").rstrip() + "\n\n" + pull_run_lines(image, digest, tags, repository)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sbom", help="stdin: imagetools --format '{{ json .SBOM }}'; stdout: the SPDX JSON")
    for name in ("lines", "body"):
        p = sub.add_parser(name)
        p.add_argument("--image", required=True, help="ghcr.io/owner/repo")
        p.add_argument("--digest", required=True)
        p.add_argument("--repository", required=True, help="Owner/Repo, for gh attestation verify -R")
        p.add_argument("--tags", nargs="*", default=[], help="tag names (without the image) to list")
        if name == "body":
            p.add_argument("--tag", required=True, help="the git tag, for the notes file name")
            p.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "sbom":
            sys.stdout.write(json.dumps(extract_spdx(sys.stdin.read()), indent=1) + "\n")
        elif args.command == "lines":
            sys.stdout.write(pull_run_lines(args.image, args.digest, args.tags, args.repository))
        else:
            sys.stdout.write(release_body(args.root, args.tag, args.image, args.digest, args.tags, args.repository))
    except (ValueError, FileNotFoundError) as exc:
        print(f"release_assets: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
