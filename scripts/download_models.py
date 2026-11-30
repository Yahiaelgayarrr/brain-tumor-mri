"""Download the released model files and verify them against ``configs/models.yaml`` (D-021). ``make models``.

Why: model weights are not in git. The sha256 list in ``configs/models.yaml`` is, so whoever runs this gets exactly the files
behind the reported numbers, or an error. An existing file is never overwritten.

The GitHub repository is private: the download uses the GitHub CLI, so run ``gh auth login`` first with an account that can read
the repository.

Each file ends up at ``<dest>/<run_id>/<file>``. A file already there with the right sha256 is skipped; one with a different
sha256 is an error (move it away yourself if it should be replaced). Exit status: 0 = every file present and verified,
1 = a missing file, a mismatch or a failed download.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "models.yaml"
Fetch = Callable[[str, str, list[str], Path], None]          # (tag, repo, asset names, output directory)


class ModelFileError(RuntimeError):
    """A model file is missing, differs from its recorded sha256, or could not be downloaded."""


@dataclass(frozen=True)
class ModelFile:
    run_id: str
    name: str
    asset: str
    size: int
    sha256: str


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def model_files(manifest: dict) -> list[ModelFile]:
    return [ModelFile(m["run_id"], f["name"], f["asset"], int(f["size"]), f["sha256"])
            for m in manifest["models"] for f in m["files"]]


def gh_fetch(tag: str, repo: str, assets: list[str], out_dir: Path) -> None:
    """``gh release download`` of the named assets into ``out_dir``."""
    command = ["gh", "release", "download", tag, "--repo", repo, "--dir", str(out_dir)]
    for asset in assets:
        command += ["--pattern", asset]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise ModelFileError("the GitHub CLI 'gh' is not installed") from exc
    except subprocess.CalledProcessError as exc:
        raise ModelFileError(f"gh release download failed (exit {exc.returncode}); the repository is private, "
                             "check 'gh auth status'") from exc


def sync(manifest: dict, dest: Path, tag: str | None = None, verify_only: bool = False, fetch: Fetch = gh_fetch) -> dict:
    """Make ``dest`` hold every file of ``manifest``; returns {"verified": [...], "downloaded": [...]}.

    All existing files are checked before anything is downloaded, so a mismatch stops the run with ``dest`` unchanged.
    """
    present, missing, wrong = [], [], []
    for item in model_files(manifest):
        target = dest / item.run_id / item.name
        if not target.exists():
            missing.append(item)
        elif target.is_file() and sha256_of(target) == item.sha256:
            present.append(str(target))
        else:
            wrong.append(str(target))
    if wrong:
        raise ModelFileError("sha256 differs from configs/models.yaml (nothing was changed or overwritten; move these files "
                             "away to download them again): " + ", ".join(wrong))
    if missing and verify_only:
        raise ModelFileError("missing: " + ", ".join(str(dest / i.run_id / i.name) for i in missing))
    downloaded = []
    if missing:
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest, prefix=".download-") as tmp:      # same filesystem as the targets
            fetch(tag or manifest["tag"], manifest["repo"], [i.asset for i in missing], Path(tmp))
            for item in missing:                                                   # verify all before placing any
                got = Path(tmp) / item.asset
                if not got.is_file():
                    raise ModelFileError(f"asset {item.asset} was not downloaded")
                if sha256_of(got) != item.sha256:
                    raise ModelFileError(f"downloaded asset {item.asset} does not match its sha256 in configs/models.yaml")
            for item in missing:
                target = dest / item.run_id / item.name
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(Path(tmp) / item.asset, target)                            # fails rather than overwrite
                downloaded.append(str(target))
    return {"verified": present, "downloaded": downloaded}


def main(argv: list[str] | None = None, fetch: Fetch = gh_fetch) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "models", help="target folder (default: models)")
    parser.add_argument("--tag", help="release tag (default: the one in configs/models.yaml)")
    parser.add_argument("--verify-only", action="store_true", help="check the files in --dest, download nothing")
    parser.add_argument("--config", type=Path, default=CONFIG, help="file list (default: configs/models.yaml)")
    args = parser.parse_args(argv)
    manifest = yaml.safe_load(args.config.read_text())
    try:
        result = sync(manifest, args.dest, args.tag, args.verify_only, fetch)
    except ModelFileError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in result["verified"]:
        print(f"ok (already present, sha256 verified)  {path}")
    for path in result["downloaded"]:
        print(f"downloaded, sha256 verified            {path}")
    print(f"{len(result['verified']) + len(result['downloaded'])} files verified in {args.dest} "
          f"({len(result['downloaded'])} downloaded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
