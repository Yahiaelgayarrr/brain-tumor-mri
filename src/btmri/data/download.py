"""Download BRISC 2025 from Kaggle, record provenance, unzip.  ``python -m btmri.data.download --config configs/audit.yaml``

Why: the zip sha256 + Kaggle ``lastUpdated`` are our only version evidence (the API exposes no version number),
so they are saved to ``data/processed/download_info.json`` and quoted by ``p1_dataset_summary.json``.
Idempotent: the download is skipped when the zip exists and matches the recorded sha256; extraction is skipped
when the raw dir already holds every file of the zip. The Kaggle token file is never opened here (the CLI reads it).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from btmri.utils.metrics_io import load_config, repo_path, sha256_file

KAGGLE = Path(sys.executable).parent / "kaggle"


def _kaggle(*args: str) -> str:
    out = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, check=True)
    return out.stdout


def kaggle_list_row(slug: str, term: str) -> dict:
    """Row of ``kaggle datasets list -s <term> --csv`` whose ref equals the slug (lastUpdated, size, …)."""
    for row in csv.DictReader(io.StringIO(_kaggle("datasets", "list", "-s", term, "--csv"))):
        if row["ref"] == slug:
            return row
    raise RuntimeError(f"{slug} not found in kaggle list")


def kaggle_metadata(slug: str) -> dict:
    """Content of ``kaggle datasets metadata`` (written to a throw-away temp dir)."""
    with tempfile.TemporaryDirectory() as tmp:
        _kaggle("datasets", "metadata", slug, "-p", tmp)
        return json.loads((Path(tmp) / "dataset-metadata.json").read_text())


def run(cfg: dict) -> dict:
    """Download (if needed), record provenance, extract (if needed). Returns the provenance dict."""
    slug = cfg["dataset"]["slug"]
    zdir, raw = repo_path(cfg["paths"]["zip_dir"]), repo_path(cfg["paths"]["raw_dir"])
    zpath = zdir / cfg["dataset"]["zip_name"]
    info_path = repo_path(cfg["paths"]["download_info"])
    old = json.loads(info_path.read_text()) if info_path.exists() else {}
    zdir.mkdir(parents=True, exist_ok=True)

    sha = sha256_file(zpath) if zpath.exists() else None
    if sha is None or (old.get("zip_sha256") and old["zip_sha256"] != sha):
        _kaggle("datasets", "download", slug, "-p", str(zdir))
        sha = sha256_file(zpath)
        print("downloaded", zpath)
    else:
        print("zip present and consistent, download skipped")

    meta = kaggle_metadata(slug)
    row = kaggle_list_row(slug, cfg["dataset"]["search_term"])
    info_keys = meta.get("info", {})
    version_keys = {k: v for k, v in info_keys.items() if "version" in k.lower()}
    info = {
        "slug": slug,
        "zip_name": zpath.name,
        "zip_bytes": zpath.stat().st_size,
        "zip_sha256": sha,
        "kaggle_list_row": row,
        "kaggle_metadata_info": {k: v for k, v in info_keys.items() if k != "description"},
        "version_fields_in_metadata": version_keys,
        "version_note": ("Kaggle API version fields: " + json.dumps(version_keys))
        if version_keys
        else "version number not exposed by API; identify the release by lastUpdated + zip sha256",
    }
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str) + "\n")

    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if all((raw / n).exists() for n in names):
            print("raw dir complete, extraction skipped")
        else:
            raw.mkdir(parents=True, exist_ok=True)
            z.extractall(raw)  # zipfile strips absolute/.. components
            print(f"extracted {len(names)} files into {raw}")
        info["zip_entries"] = len(names)
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str) + "\n")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
