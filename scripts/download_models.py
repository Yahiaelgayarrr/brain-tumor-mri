"""Download the released model files and verify them against ``configs/models.yaml`` (D-021). ``make models``.

Why: model weights are not in git. The sha256 list in ``configs/models.yaml`` is, so whoever runs this gets exactly the files
behind the reported numbers, or an error. An existing file is never overwritten.

Two sources hold the same files (same asset names, same sha256 check):

* ``--source github`` (default): the ``models-v1`` release. The repository is private, so the download uses the GitHub CLI; run
  ``gh auth login`` first with an account that can read the repository.
* ``--source hf``: the public Hugging Face mirror named in ``configs/models_hf.yaml``, pinned to one commit. Plain HTTPS from the
  standard library; no account and no token.

Each file ends up at ``<dest>/<run_id>/<file>``. A file already there with the right sha256 is skipped; one with a different
sha256 is an error (move it away yourself if it should be replaced). Exit status: 0 = every file present and verified,
1 = a missing file, a mismatch or a failed download.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "models.yaml"
HF_CONFIG = REPO_ROOT / "configs" / "models_hf.yaml"
HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/{asset}"
USER_AGENT = "btmri-download-models"                          # generic on purpose: no personal details in requests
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


def hf_url(repo: str, revision: str, asset: str) -> str:
    """Download URL of one file at one pinned commit of a public model repository."""
    return HF_URL.format(repo=repo, revision=revision, asset=asset)


def hf_fetcher(hf: dict) -> Fetch:
    """A ``Fetch`` for the public mirror; ``hf`` holds ``hf_repo`` and ``hf_revision`` (the GitHub tag and repo are ignored)."""
    def fetch(tag: str, repo: str, assets: list[str], out_dir: Path) -> None:
        for asset in assets:
            url = hf_url(hf["hf_repo"], hf["hf_revision"], asset)
            print(f"downloading {url}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=60) as response, open(out_dir / asset, "wb") as handle:
                    shutil.copyfileobj(response, handle, 1 << 20)
            except OSError as exc:                            # URLError / HTTPError are OSError subclasses
                raise ModelFileError(f"download of {asset} from Hugging Face failed: {exc}") from exc
    return fetch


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


def main(argv: list[str] | None = None, fetch: Fetch | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "models", help="target folder (default: models)")
    parser.add_argument("--tag", help="release tag (default: the one in configs/models.yaml)")
    parser.add_argument("--verify-only", action="store_true", help="check the files in --dest, download nothing")
    parser.add_argument("--config", type=Path, default=CONFIG, help="file list (default: configs/models.yaml)")
    parser.add_argument("--source", choices=("github", "hf"), default="github",
                        help="github = the private release (needs gh auth); hf = the public Hugging Face mirror")
    parser.add_argument("--hf-config", type=Path, default=HF_CONFIG, help="mirror repo and revision (default: configs/models_hf.yaml)")
    args = parser.parse_args(argv)
    if args.source == "hf" and args.tag:
        parser.error("--tag applies to --source github only; the mirror revision is in configs/models_hf.yaml")
    if fetch is None:
        fetch = hf_fetcher(yaml.safe_load(args.hf_config.read_text())) if args.source == "hf" else gh_fetch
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
