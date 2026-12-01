"""P7.1 fresh-clone checks.  ``python -m btmri.report.repro_verify {raw,env,weights} ...``

Why: "the fresh clone has the same inputs" must itself be a number in a JSON file: every raw file against the P1 sha256 manifest,
the installed packages against the original freeze, and the released weights against ``configs/models.yaml``.

The P1 manifest (``data/processed/manifest.csv`` of the original clone) is not in git; it is accepted as the reference only if its
sha256 equals the ``data_manifest_hash`` committed in ``reports/metrics/p1_dataset_summary.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml

from btmri.data.index import build_manifest
from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import json_safe, load_config, repo_path, sha256_file
from btmri.utils.paths import METRICS, REPO_ROOT
from btmri.utils.run_meta import build_run_record, save_run_record

P1_SUMMARY = METRICS / "p1_dataset_summary.json"
ENV_JSON = METRICS / "p7_repro_env.json"
DATA_JSON = METRICS / "p7_repro_data.json"
LIST_CAP = 200


def compare_manifests(reference: pd.DataFrame, rebuilt: pd.DataFrame) -> dict:
    """Per-file sha256 comparison by ``rel_path``; counts are complete, the mismatch lists are kept whole."""
    ref = dict(zip(reference["rel_path"], reference["sha256"]))
    new = dict(zip(rebuilt["rel_path"], rebuilt["sha256"]))
    shared = ref.keys() & new.keys()
    mismatch = sorted(p for p in shared if ref[p] != new[p])
    missing = sorted(ref.keys() - new.keys())
    extra = sorted(new.keys() - ref.keys())
    return {
        "n_files": len(ref),
        "n_match": len(shared) - len(mismatch),
        "n_mismatch": len(mismatch),
        "n_missing": len(missing),
        "n_extra": len(extra),
        "mismatch": mismatch,
        "missing": missing,
        "extra": extra,
    }


def folder_counts(paths: pd.Series) -> dict:
    """Number of files per folder (parent of ``rel_path``)."""
    folders = paths.map(lambda p: Path(p).parent.as_posix())
    return {k: int(v) for k, v in folders.value_counts().sort_index().items()}


def freeze_diff(original: list[str], new: list[str]) -> dict:
    """Differences between two ``uv pip freeze`` outputs; the editable-install path line is expected to differ."""

    def packages(lines: list[str]) -> set[str]:
        return {ln.strip() for ln in lines if ln.strip() and not ln.startswith(("-e ", "#"))}

    def editable(lines: list[str]) -> list[str]:
        return [ln.strip() for ln in lines if ln.startswith("-e ")]

    a, b = packages(original), packages(new)
    return {
        "n_packages_original": len(a),
        "n_packages_new": len(b),
        "n_package_differences": len(a ^ b),
        "only_in_original": sorted(a - b),
        "only_in_new": sorted(b - a),
        "editable_original": editable(original),
        "editable_new": editable(new),
    }


def torch_pins(requirements: list[str]) -> dict:
    """``name -> version`` from requirements-torch.txt."""
    return dict(m.groups() for ln in requirements if (m := re.match(r"^([A-Za-z0-9_-]+)==([^\s#]+)", ln)))


def disk_usage_bytes(root: Path) -> int:
    """Total size of the regular files under ``root`` (symlinks are not followed)."""
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def _record(
    run_id: str, task: str, config: dict, metrics: dict, artifacts: list[str], manifest_hash: str | None
) -> dict:
    rec = build_run_record(run_id, 7, task, config, 42, json_safe(metrics), artifacts)
    rec["data_manifest_hash"] = manifest_hash
    rec["code_hash"] = compute_code_hash()
    return rec


def verify_raw(reference: Path, original_raw: Path | None, download_wall_s: float | None, out: Path = DATA_JSON) -> int:
    """Hash every file of this clone's raw data against the authenticated P1 manifest; return 0 only if all match."""
    cfg = load_config(repo_path("configs/audit.yaml"))
    p1 = json.loads(P1_SUMMARY.read_text())
    committed = p1["data_manifest_hash"]
    reference_hash = sha256_file(reference)
    if reference_hash != committed:
        raise SystemExit(f"reference manifest sha256 {reference_hash} != committed P1 data_manifest_hash {committed}")
    ref = pd.read_csv(reference, usecols=["rel_path", "sha256"])
    new = build_manifest(repo_path(cfg["paths"]["raw_dir"]), cfg["index"]["workers"])
    rebuilt_hash = hashlib.sha256(new.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    result = compare_manifests(ref, new)

    zpath = repo_path(cfg["paths"]["zip_dir"]) / cfg["dataset"]["zip_name"]
    zip_sha = sha256_file(zpath) if zpath.exists() else None
    expected_zip = p1["metrics"]["source"]["zip_sha256"]
    all_match = result["n_match"] == result["n_files"] and not (result["n_missing"] or result["n_extra"])

    listing = None
    if original_raw is not None:  # read-only listing: names only, nothing is opened or written there
        mine = {
            p.relative_to(repo_path("data/raw")).as_posix() for p in repo_path("data/raw").rglob("*") if p.is_file()
        }
        theirs = {p.relative_to(original_raw).as_posix() for p in original_raw.rglob("*") if p.is_file()}
        listing = {
            "n_files_this_clone": len(mine),
            "n_files_original": len(theirs),
            "only_in_original": sorted(theirs - mine)[:LIST_CAP],
            "only_in_this_clone": sorted(mine - theirs)[:LIST_CAP],
        }

    reason = (
        "every file matches the P1 sha256 manifest"
        if all_match
        else f"{result['n_mismatch']} mismatched, {result['n_missing']} missing, {result['n_extra']} extra files"
    )
    raw = {
        "raw_source": "kaggle" if all_match else "rejected",
        "reason": reason,
        **result,
        "counts_per_folder": folder_counts(new["rel_path"]),
        "counts_per_folder_equal": folder_counts(new["rel_path"]) == folder_counts(ref["rel_path"]),
        "manifest_reference": str(reference),
        "manifest_reference_sha256": reference_hash,
        "manifest_hash_committed_in": str(P1_SUMMARY.relative_to(REPO_ROOT)),
        "manifest_rebuilt_sha256": rebuilt_hash,
        "manifest_rebuilt_equals_p1": rebuilt_hash == committed,
        "zip_sha256": zip_sha,
        "zip_sha256_p1": expected_zip,
        "zip_sha256_equals_p1": zip_sha == expected_zip,
        "download_wall_s": download_wall_s,
        "listing_vs_original": listing,
    }

    metrics = json.loads(out.read_text())["metrics"] if out.exists() else {}  # P7.2 adds "processed" beside "raw"
    metrics["raw"] = raw
    save_run_record(_record("P7-REP-001", "REP", cfg, metrics, [str(out.relative_to(REPO_ROOT))], rebuilt_hash), out)
    print(
        json.dumps(
            {
                k: raw[k]
                for k in (
                    "raw_source",
                    "reason",
                    "n_files",
                    "n_match",
                    "n_mismatch",
                    "n_missing",
                    "n_extra",
                    "manifest_rebuilt_equals_p1",
                    "zip_sha256_equals_p1",
                )
            },
            indent=2,
        )
    )
    return 0 if all_match else 1


def add_freeze(original: Path, new: Path, out: Path = ENV_JSON) -> int:
    """Add the freeze comparison and torch-pin check to the env-check record; return 0 only if both agree."""
    rec = json.loads(out.read_text())
    diff = freeze_diff(original.read_text().splitlines(), new.read_text().splitlines())
    pins = torch_pins(repo_path("requirements-torch.txt").read_text().splitlines())
    pin_ok = {
        n: {"pin": v, "installed": metadata.version(n), "match": metadata.version(n).split("+")[0] == v}
        for n, v in pins.items()
    }
    rec["metrics"]["freeze_diff"] = {
        **diff,
        "original": str(original.relative_to(REPO_ROOT)),
        "new": str(new.relative_to(REPO_ROOT)),
    }
    rec["metrics"]["torch_pins"] = pin_ok
    rec["code_hash"] = compute_code_hash()
    rec["artifacts"] = sorted({*rec["artifacts"], str(new.relative_to(REPO_ROOT))})
    save_run_record(rec, out)
    ok = diff["n_package_differences"] == 0 and all(p["match"] for p in pin_ok.values())
    print(json.dumps({"freeze_package_differences": diff["n_package_differences"], "torch_pins": pin_ok}, indent=2))
    return 0 if ok else 1


def add_weights(models_dir: Path, out: Path = ENV_JSON) -> int:
    """Re-hash every released file on disk against ``configs/models.yaml``; return 0 only if all verify."""
    manifest = yaml.safe_load(repo_path("configs/models.yaml").read_text())
    files = []
    for model in manifest["models"]:
        for f in model["files"]:
            path = models_dir / model["run_id"] / f["name"]
            got = sha256_file(path) if path.is_file() else None
            files.append(
                {
                    "run_id": model["run_id"],
                    "name": f["name"],
                    "sha256": got,
                    "sha256_expected": f["sha256"],
                    "verified": got == f["sha256"],
                }
            )
    section = {
        "tag": manifest["tag"],
        "n_expected": len(files),
        "n_verified": sum(f["verified"] for f in files),
        "n_checkpoints_verified": sum(f["verified"] for f in files if f["name"] == "best.pt"),
        "n_configs_verified": sum(f["verified"] for f in files if f["name"] == "config.yaml"),
        "files": files,
    }
    rec = json.loads(out.read_text())
    rec["metrics"]["weights_download"] = section
    rec["metrics"]["disk"] = {
        "bytes_used": {d: disk_usage_bytes(repo_path(d)) for d in (".venv", "data/raw", "models")},
        "free_bytes": shutil.disk_usage(REPO_ROOT).free,
    }
    rec["code_hash"] = compute_code_hash()
    save_run_record(rec, out)
    print({k: v for k, v in section.items() if k != "files"})
    return 0 if section["n_verified"] == section["n_expected"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    raw = sub.add_parser("raw")
    raw.add_argument(
        "--reference", type=Path, required=True, help="P1 manifest.csv (checked against the committed hash)"
    )
    raw.add_argument("--original-raw", type=Path, help="original data/raw, listed read-only")
    raw.add_argument("--download-wall-s", type=float)
    env = sub.add_parser("env")
    env.add_argument("--original", type=Path, default=repo_path("reports/env/pip_freeze_p1.txt"))
    env.add_argument("--new", type=Path, default=repo_path("reports/env/p7_repro_freeze.txt"))
    weights = sub.add_parser("weights")
    weights.add_argument("--models-dir", type=Path, default=repo_path("models"))
    args = ap.parse_args(argv)
    if args.cmd == "raw":
        return verify_raw(args.reference, args.original_raw, args.download_wall_s)
    if args.cmd == "env":
        return add_freeze(args.original.resolve(), args.new.resolve())
    return add_weights(args.models_dir)


if __name__ == "__main__":
    sys.exit(main())
