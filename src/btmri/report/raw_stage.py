"""P7.6: first stage of ``make reproduce``.  ``python -m btmri.report.raw_stage``  (``make raw``)

Download BRISC only if ``data/raw`` is absent, then hash every file and require the manifest sha256 to equal the
``data_manifest_hash`` committed in ``reports/metrics/p1_dataset_summary.json``.

Why: a reproduction on different input files proves nothing. This stage only reads raw data once it exists and writes no
report or processed file, so it can be run any number of times.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from btmri.data.index import build_manifest
from btmri.utils.metrics_io import load_config, repo_path
from btmri.utils.paths import METRICS

P1_SUMMARY = METRICS / "p1_dataset_summary.json"


def manifest_sha256(raw_dir: Path, workers: int) -> str:
    """The hash ``btmri.data.index`` stamps on metrics files, computed without writing the manifest."""
    table = build_manifest(raw_dir, workers)
    return hashlib.sha256(table.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def main() -> int:
    cfg = load_config(repo_path("configs/audit.yaml"))
    raw = repo_path(cfg["paths"]["raw_dir"])
    if raw.is_dir() and any(raw.iterdir()):
        print(f"{raw} present, download skipped")
    else:
        from btmri.data.download import run as download  # needs the Kaggle CLI and its token

        download(cfg)
        subprocess.run(["chmod", "-R", "a-w", str(raw)], check=True)  # CLAUDE.md §5: raw is read-only afterwards
    expected = json.loads(P1_SUMMARY.read_text())["data_manifest_hash"]
    got = manifest_sha256(raw, cfg["index"]["workers"])
    if got != expected:
        print(f"ERROR: data/raw manifest sha256 {got} != committed P1 data_manifest_hash {expected}", file=sys.stderr)
        return 1
    print(f"data/raw verified: manifest sha256 {got} equals the committed P1 data_manifest_hash")
    return 0


if __name__ == "__main__":
    sys.exit(main())
