"""Build the ``models-v1`` release inputs from ``models/`` (D-021). Nothing in ``models/`` is changed; nothing is uploaded.

``python scripts/make_release.py --write-config``      writes configs/models.yaml (sizes and sha256 computed from models/)
``python scripts/make_release.py --stage DIR``         copies the assets (flat names <run_id>__<file>) into DIR, with
                                                       SHA256SUMS.txt and the release notes, all generated from models.yaml
Why generated: no sha256 or file name in the release is typed by hand.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import yaml
from download_models import CONFIG, REPO_ROOT, model_files, sha256_of

TAG = "models-v1"
REPO = "Yahiaelgayarrr/brain-tumor-mri"
MAX_ASSET_BYTES = 2 * 1024**3  # GitHub limit per release asset
SUMS, NOTES = "SHA256SUMS.txt", "release_notes.md"
# run ID, role, files predict() reads (config.yaml ships too: A22)
MODELS = (
    ("P3-CLS-006", "classifier", ("best.pt", "config.yaml", "calibration.json", "threshold.json")),
    ("P3-PLN-002", "plane", ("best.pt", "config.yaml")),
    ("P4-SEG-005", "segmenter", ("best.pt", "config.yaml", "postprocess.json", "seg_meta.json")),
)


def build_manifest(models_dir: Path) -> dict:
    models = []
    for run_id, role, names in MODELS:
        files = [
            {
                "name": name,
                "asset": f"{run_id}__{name}",
                "size": (models_dir / run_id / name).stat().st_size,
                "sha256": sha256_of(models_dir / run_id / name),
            }
            for name in names
        ]
        models.append({"run_id": run_id, "role": role, "files": files})
    return {"tag": TAG, "repo": REPO, "models": models}


def sums_text(manifest: dict) -> str:
    return "".join(f"{f.sha256}  {f.asset}\n" for f in model_files(manifest))


def notes_text(manifest: dict, commit: str) -> str:
    rows = "\n".join(
        f"| {m['run_id']} | {m['role']} | `{f['asset']}` | {f['size']} | `{f['sha256']}` |"
        for m in manifest["models"]
        for f in m["files"]
    )
    return f"""Frozen model files of the brain tumor MRI project (decision D-021).

**Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions.**

The weights are the frozen P3/P4 checkpoints evaluated up to tag `p5`; this release was made at commit `{commit}`.

Get them with `make models` (public repository since 2026-12-01: no account or token). `SHA256SUMS.txt` lists the same checksums.

| run ID | role | asset | bytes | sha256 |
|---|---|---|---|---|
{rows}
"""


def stage(manifest: dict, models_dir: Path, out_dir: Path, commit: str) -> list[Path]:
    """Copy every asset into the new folder ``out_dir`` under its flat name, checking size limit and sha256."""
    out_dir.mkdir(parents=True, exist_ok=False)
    assets = []
    for item in model_files(manifest):
        if item.size >= MAX_ASSET_BYTES:
            raise RuntimeError(f"{item.asset} is {item.size} bytes, not below the 2 GB asset limit")
        target = out_dir / item.asset
        shutil.copyfile(models_dir / item.run_id / item.name, target)
        if sha256_of(target) != item.sha256:
            raise RuntimeError(f"{item.asset}: file in models/ differs from configs/models.yaml")
        assets.append(target)
    (out_dir / SUMS).write_text(sums_text(manifest))
    (out_dir / NOTES).write_text(notes_text(manifest, commit))
    return [*assets, out_dir / SUMS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--stage", type=Path, metavar="DIR")
    args = parser.parse_args()
    if args.write_config:
        header = "# D-021 model release. Written by `python scripts/make_release.py --write-config` from models/; do not edit by hand.\n"
        CONFIG.write_text(header + yaml.safe_dump(build_manifest(args.models_dir), sort_keys=False, width=120))
        print(f"wrote {CONFIG}")
    if args.stage:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        for path in stage(yaml.safe_load(CONFIG.read_text()), args.models_dir, args.stage, commit):
            print(f"{path.stat().st_size:>12}  {path}")


if __name__ == "__main__":
    main()
