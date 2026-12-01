"""Compare three descriptions of one image: its labels, ``btmri about --json`` and the config files (P8a.5, Brief
K4).

Why: the provenance surface is only worth something if the three agree. The labels are what a registry shows,
``about`` is what the running program says, and ``configs/models.yaml`` + ``configs/models_hf.yaml`` are the
records of the release. The expected labels come from ``labels.build_labels`` (the generator the build used), so
there is no second list of keys to keep in step.

Run: ``python scripts/docker/check_labels.py --image IMAGE --about about.json --git-sha SHA --epoch N [--version
V]`` (``--inspect FILE`` reads a saved ``docker inspect`` instead of calling Docker). Exit status 0 = all agree,
1 = differences."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import labels as gen

OWN_PREFIX = gen.OWN


def image_labels(inspect: list | dict) -> dict[str, str]:
    """``Config.Labels`` of a ``docker inspect`` document (a one-element list, as Docker prints it)."""
    doc = inspect[0] if isinstance(inspect, list) else inspect
    return dict(doc.get("Config", {}).get("Labels") or {})


def compare_labels(actual: dict[str, str], expected: dict[str, str]) -> list[str]:
    """Differences between the image's labels and the generated ones.

    Reported: a wrong value, a missing label, an unexpected ``io.btmri.*`` label. Labels of other namespaces (for
    example from a base image) are ignored.
    """
    problems = [
        f"label {k}: image has {actual[k]!r}, expected {v!r}"
        for k, v in expected.items()
        if k in actual and actual[k] != v
    ]
    problems += [f"label {k}: missing from the image" for k in expected if k not in actual]
    problems += [
        f"label {k}: not produced by labels.py" for k in actual if k.startswith(OWN_PREFIX) and k not in expected
    ]
    return problems


def compare_about(about: dict, expected: dict[str, str]) -> list[str]:
    """``btmri about --json`` against the same expected labels.

    Compared: version, commit, release, Hugging Face repository and revision, and for every model its role, run id
    and the sha256 of ``best.pt``.
    """
    problems = []

    def need(name: str, got, label: str) -> None:
        if got != expected[label]:
            problems.append(f"about {name} is {got!r}, label {label} says {expected[label]!r}")

    need("package_version", about.get("package_version"), gen.OCI + "version")
    need("git_sha", about.get("git_sha"), gen.OCI + "revision")
    need("release_tag", about.get("release_tag"), gen.OWN + "release")
    need("hf_repo", about.get("hf_repo"), gen.OWN + "hf.repo")
    need("hf_revision", about.get("hf_revision"), gen.OWN + "hf.revision")
    seen = set()
    for model in about.get("models", []):
        role = model["role"]
        seen.add(role)
        best = next((f for f in model["files"] if f["name"] == "best.pt"), None)
        if f"{gen.OWN}model.{role}.run_id" not in expected:
            problems.append(f"about lists the role {role!r}, which has no label")
            continue
        need(f"{role} run_id", model["run_id"], f"{gen.OWN}model.{role}.run_id")
        need(f"{role} best.pt sha256", best and best["sha256"], f"{gen.OWN}model.{role}.sha256")
        if not all(f.get("verified") for f in model["files"]):
            problems.append(f"about: files of {role} are not verified on disk")
    expected_roles = {k.split(".")[3] for k in expected if k.startswith(gen.OWN + "model.")}
    problems += [f"about does not list the role {r!r}" for r in sorted(expected_roles - seen)]
    if about.get("weights_verified") is not True:
        problems.append(f"about weights_verified is {about.get('weights_verified')!r}, expected True")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="image to inspect with `docker image inspect`")
    source.add_argument("--inspect", type=Path, help="a saved `docker inspect` document")
    parser.add_argument(
        "--about", required=True, help="output of `btmri about --json` from that image (file, or - for stdin)"
    )
    parser.add_argument("--git-sha", required=True)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--version")
    parser.add_argument("--root", type=Path, default=gen.REPO_ROOT)
    args = parser.parse_args(argv)
    if args.image:
        done = subprocess.run(["docker", "image", "inspect", args.image], capture_output=True, text=True)
        if done.returncode != 0:
            print(f"ERROR: docker image inspect failed: {done.stderr.strip()}", file=sys.stderr)
            return 1
        inspect = json.loads(done.stdout)
    else:
        inspect = json.loads(args.inspect.read_text())
    expected = gen.build_labels(args.root, args.git_sha, args.epoch, args.version)
    problems = compare_labels(image_labels(inspect), expected) + compare_about(
        json.loads(sys.stdin.read() if args.about == "-" else Path(args.about).read_text()), expected
    )
    for line in problems:
        print(f"MISMATCH: {line}")
    verdict = "OK" if not problems else f"{len(problems)} difference(s)"
    print(f"labels = about = configs: {verdict} ({len(expected)} labels)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
