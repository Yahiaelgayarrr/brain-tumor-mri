"""Shared writer for metrics JSON files (CLAUDE.md §7).

Why: every reported number must carry run_id, git hash, config, seed, data_manifest_hash, env … .
This wraps the P0 record builder (``run_meta``) and fills ``data_manifest_hash`` from the P1 manifest, so
no script has to remember the required fields.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import REQUIRED_FIELDS, build_run_record, save_run_record


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """sha256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_config(path: str | Path) -> dict:
    """Read a YAML config (relative paths are resolved against the repo root by callers via ``repo_path``)."""
    with open(path) as fh:
        return yaml.safe_load(fh)


def repo_path(rel: str | Path) -> Path:
    """Resolve a config path against the repo root (no hard-coded absolute paths)."""
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def manifest_hash(cfg: dict) -> str | None:
    """data_manifest_hash := sha256 of data/processed/manifest.csv (None if not built yet)."""
    p = repo_path(cfg["paths"]["manifest_csv"])
    return sha256_file(p) if p.exists() else None


def write_metrics_json(path: str | Path, *, run_id: str, phase: int | str, task: str, cfg: dict,
                       metrics: dict[str, Any], artifacts: list[str] | dict, split: str | None = None) -> Path:
    """Write ``reports/metrics/<name>.json`` with all CLAUDE.md §7 required fields."""
    rec = build_run_record(run_id, phase, task, cfg, int(cfg.get("seed", 42)), metrics, artifacts, split)
    rec["data_manifest_hash"] = manifest_hash(cfg)
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    assert not missing, f"record misses required fields: {missing}"
    return save_run_record(rec, path)
