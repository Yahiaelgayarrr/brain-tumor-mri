"""``build_info()``: what this build is, from one function (P8a.4, D-023 / Brief K4).

Why one function: the command ``btmri about``, the ``build`` block of ``btmri predict --json`` and the app's "About
this build" expander must never disagree, and a later container label check compares against the same source. Nothing
here is typed by hand: versions come from the package files, model facts from ``configs/models.yaml`` /
``configs/models_hf.yaml``, and the CPU numerics counts from the parity JSON (path included).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path

import torch
import yaml

from btmri.inference.models import MODELS_DIR_ENV, resolve_device
from btmri.inference.predict import cpu_parity_counts
from btmri.inference.preprocess import DEFAULT_CONFIG
from btmri.utils.metrics_io import load_config, repo_path
from btmri.utils.paths import REPO_ROOT

GIT_SHA_ENV = "BTMRI_GIT_SHA"  # baked in by the Docker build; wins over git
MODELS_YAML = "configs/models.yaml"
MODELS_HF_YAML = "configs/models_hf.yaml"
NUMERICS_CPU = (
    "CPU, fp32 (D-021/A22): GPU results (bf16) were reported; on CPU borderline images can get another answer."
)
NUMERICS_CUDA = "CUDA, bf16 autocast, at the batch sizes of the reported validation runs (A22)."


def package_version() -> str:
    """The ``version`` of pyproject.toml when the source tree is there, else the installed package metadata."""
    pyproject = REPO_ROOT / "pyproject.toml"
    if pyproject.is_file():
        return tomllib.loads(pyproject.read_text())["project"]["version"]
    return metadata.version("btmri")


def git_sha() -> str:
    """``BTMRI_GIT_SHA`` if set, else ``git rev-parse HEAD`` of the source tree, else "unknown"."""
    env = os.environ.get(GIT_SHA_ENV, "").strip()
    if env:
        return env
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and len(sha) == 40 else "unknown"


def resolve_models_dir(override: str | Path | None = None, config_path: str | Path = DEFAULT_CONFIG) -> Path:
    """``override``, else ``$BTMRI_MODELS_DIR``, else ``paths.models_dir`` of the inference config (the existing
    default)."""
    chosen = override or os.environ.get(MODELS_DIR_ENV) or load_config(repo_path(config_path))["paths"]["models_dir"]
    return repo_path(chosen)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def model_entries(models_dir: Path, verify: bool) -> list[dict]:
    """Run id, role and every file of ``configs/models.yaml``; with ``verify``, whether the file on disk has that
    sha256."""
    manifest = yaml.safe_load(repo_path(MODELS_YAML).read_text())
    out = []
    for model in manifest["models"]:
        files = []
        for f in model["files"]:
            path = models_dir / model["run_id"] / f["name"]
            entry = {"name": f["name"], "size": int(f["size"]), "sha256": f["sha256"], "present": path.is_file()}
            if verify:
                entry["verified"] = entry["present"] and sha256_file(path) == f["sha256"]
            files.append(entry)
        out.append({"run_id": model["run_id"], "role": model["role"], "files": files})
    return out


def build_info(
    models_dir: str | Path | None = None,
    device: str | None = "cpu",
    verify: bool = True,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict:
    """Everything about this build as a plain dict (JSON-ready).

    ``weights_verified`` is True when every released file is present with the recorded sha256, False when one is
    missing or differs, and None when ``verify`` is off. ``device`` None/"auto" follows the inference config.
    """
    directory = resolve_models_dir(models_dir, config_path)
    device_name = resolve_device(device, config_path)
    entries = model_entries(directory, verify)
    hf = yaml.safe_load(repo_path(MODELS_HF_YAML).read_text())
    counts = cpu_parity_counts(config_path)
    import torchvision  # local: keeps `btmri --help` light

    return {
        "package_version": package_version(),
        "git_sha": git_sha(),
        "models": entries,
        "release_tag": yaml.safe_load(repo_path(MODELS_YAML).read_text())["tag"],
        "hf_repo": hf["hf_repo"],
        "hf_revision": hf["hf_revision"],
        "models_dir": str(directory),
        "weights_verified": all(f["verified"] for m in entries for f in m["files"]) if verify else None,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": device_name,
        "precision": "fp32" if device_name == "cpu" else "bf16",
        "numerics": {
            "note": NUMERICS_CPU if device_name == "cpu" else NUMERICS_CUDA,
            "cpu_val_decision_differences": counts["n_diff"],
            "cpu_val_decisions_compared": counts["n"],
            "source": counts["source"],
        },
    }


def render_text(info: dict) -> str:
    """The human-readable form used by ``btmri about`` and the app expander (markdown-friendly plain lines)."""
    num = info["numerics"]
    lines = [
        f"btmri {info['package_version']}  (git {info['git_sha'][:12]})",
        f"torch {info['torch']}, torchvision {info['torchvision']}; device {info['device']}, {info['precision']}",
        f"numerics: {num['note']} {num['cpu_val_decision_differences']} of {num['cpu_val_decisions_compared']} "
        f"validation decisions differed on CPU ({num['source']})",
        f"models: release {info['release_tag']}; Hugging Face {info['hf_repo']} @ {info['hf_revision']}",
        f"weights in {info['models_dir']}: "
        + {True: "all sha256 verified", False: "MISSING or different from the recorded sha256", None: "not checked"}[
            info["weights_verified"]
        ],
    ]
    for m in info["models"]:
        best = next(f for f in m["files"] if f["name"] == "best.pt")
        lines.append(f"  {m['role']:<10} {m['run_id']}  best.pt {best['size']} bytes  sha256 {best['sha256']}")
    return "\n".join(lines)
