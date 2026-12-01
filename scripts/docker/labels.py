"""The OCI and ``io.btmri.*`` labels of the image, from the files that already say the facts (P8a.5, K4).

Why a generator: a label typed into the Dockerfile can drift from ``configs/models.yaml`` without anybody
noticing. Every value here is read from ``pyproject.toml``, ``configs/models.yaml``, ``configs/models_hf.yaml``
or the golden file, or is passed in (git SHA, commit time). The image build, the smoke test (``check_labels.py``)
and the CI job (P8a.6) use this one function.

Run: ``python scripts/docker/labels.py --git-sha SHA --epoch SECONDS [--format args|lines|json] [--version X]``

* args  -> ``--label 'key=value' ...`` for ``docker build`` (shell-quoted)
* lines -> one ``key=value`` per line (for ``docker/metadata-action`` style inputs)
* json  -> an object

Standard library plus PyYAML (already needed by the project).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LICENSES = "MIT AND CC-BY-4.0"
GOLDEN = "tests/golden/contract_v1.json"
OCI = "org.opencontainers.image."
OWN = "io.btmri."


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iso_utc(epoch: int) -> str:
    """RFC 3339 UTC time of ``SOURCE_DATE_EPOCH`` (the commit time), so the same commit gives the same label."""
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_labels(root: Path, git_sha: str, epoch: int, version: str | None = None) -> dict[str, str]:
    """``{label: value}`` for one build.

    ``version`` defaults to the package version of ``pyproject.toml``; CI passes the release tag instead.
    """
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    models = yaml.safe_load((root / "configs" / "models.yaml").read_text())
    hf = yaml.safe_load((root / "configs" / "models_hf.yaml").read_text())
    repo_url = f"https://github.com/{models['repo']}"
    labels = {
        OCI + "title": "brain-tumor-mri",
        OCI + "description": project["description"],
        OCI + "source": repo_url,
        OCI + "url": repo_url,
        OCI + "documentation": f"{repo_url}/blob/main/docs/DOCKER.md",
        OCI + "revision": git_sha,
        OCI + "version": version or project["version"],
        OCI + "created": iso_utc(epoch),
        OCI + "licenses": LICENSES,
        OWN + "release": models["tag"],
        OWN + "hf.repo": hf["hf_repo"],
        OWN + "hf.revision": hf["hf_revision"],
        OWN + "golden.sha256": sha256_of(root / GOLDEN),
    }
    for model in models["models"]:
        best = next(f for f in model["files"] if f["name"] == "best.pt")
        labels[f"{OWN}model.{model['role']}.run_id"] = model["run_id"]
        labels[f"{OWN}model.{model['role']}.sha256"] = best["sha256"]
    return labels


def render(labels: dict[str, str], form: str) -> str:
    if form == "json":
        return json.dumps(labels, indent=2, sort_keys=True)
    if form == "lines":
        return "\n".join(f"{k}={v}" for k, v in sorted(labels.items()))
    return " ".join(f"--label {shlex.quote(f'{k}={v}')}" for k, v in sorted(labels.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--git-sha", required=True, help="full commit SHA (40 hex digits)")
    parser.add_argument("--epoch", required=True, type=int, help="SOURCE_DATE_EPOCH: commit time in seconds since 1970")
    parser.add_argument("--version", help="override of the package version (CI passes the release tag)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--format", choices=("args", "lines", "json"), default="args")
    args = parser.parse_args(argv)
    if len(args.git_sha) != 40 or any(c not in "0123456789abcdef" for c in args.git_sha):
        print("ERROR: --git-sha must be the full 40-digit commit SHA", file=sys.stderr)
        return 2
    print(render(build_labels(args.root, args.git_sha, args.epoch, args.version), args.format))
    return 0


if __name__ == "__main__":
    sys.exit(main())
