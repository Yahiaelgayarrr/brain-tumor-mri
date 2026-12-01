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

from btmri.utils.code_hash import compute_code_hash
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


def json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to Python natives and NaN/NA to None (valid JSON, no 'NaN' tokens)."""
    import math

    import numpy as np
    import pandas as pd

    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if obj is None or obj is pd.NA:
        return None
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def write_metrics_json(
    path: str | Path,
    *,
    run_id: str,
    phase: int | str,
    task: str,
    cfg: dict,
    metrics: dict[str, Any],
    artifacts: list[str] | dict,
    split: str | None = None,
) -> Path:
    """Write ``reports/metrics/<name>.json`` with all CLAUDE.md §7 required fields."""
    rec = build_run_record(run_id, phase, task, cfg, int(cfg.get("seed", 42)), json_safe(metrics), artifacts, split)
    rec["data_manifest_hash"] = manifest_hash(cfg)
    rec["code_hash"] = compute_code_hash()  # see btmri.utils.code_hash: ties the number to the exact code
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    assert not missing, f"record misses required fields: {missing}"
    return save_run_record(rec, path)
