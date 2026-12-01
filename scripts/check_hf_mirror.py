"""Re-check the public Hugging Face mirror after an upload: ``.venv/bin/python scripts/check_hf_mirror.py``.

Why: re-uploading the model card moves the mirror to a new revision. This downloads every released file from the pinned revision
into an empty temporary folder (sha256 against ``configs/models.yaml``), compares the mirror's README with the committed model
card, and records both under ``metrics.hf_recheck`` of ``reports/metrics/p7_readme_check.json``. The earlier record is kept.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.run_meta import git_state, save_run_record

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_models as D  # noqa: E402

OUT = D.REPO_ROOT / "reports" / "metrics" / "p7_readme_check.json"
CARD = D.REPO_ROOT / "docs" / "release" / "MODEL_CARD.md"


def main() -> int:
    hf = yaml.safe_load(D.HF_CONFIG.read_text())
    manifest = yaml.safe_load(D.CONFIG.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        result = D.sync(manifest, Path(tmp), fetch=D.hf_fetcher(hf))  # raises on any sha256 mismatch
    request = urllib.request.Request(
        D.hf_url(hf["hf_repo"], hf["hf_revision"], "README.md"), headers={"User-Agent": D.USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        remote = response.read()
    n_expected, n_match = len(D.model_files(manifest)), len(result["downloaded"])
    card_equal = remote == CARD.read_bytes()
    git_hash, dirty = git_state()
    record = json.loads(OUT.read_text())
    record["metrics"]["hf_recheck"] = {
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "git_hash": git_hash,
        "git_dirty": dirty,
        "code_hash": compute_code_hash(),
        "hf_repo": hf["hf_repo"],
        "hf_revision": hf["hf_revision"],
        "n_expected": n_expected,
        "n_sha256_match": n_match,
        "model_card_sha256": hashlib.sha256(remote).hexdigest(),
        "model_card_equals_committed": card_equal,
        "pass": n_match == n_expected and card_equal,
    }
    save_run_record(record, OUT)
    print(json.dumps(record["metrics"]["hf_recheck"], indent=2))
    return 0 if record["metrics"]["hf_recheck"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
