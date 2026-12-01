"""P1.7 reproducibility check. ``python -m btmri.audit.repro_check --config configs/audit.yaml``

After the P1 chain was re-run from ``data/raw``, compare the ``metrics`` section of every ``reports/metrics/p1_*.json``
with the version committed in git (``git show HEAD:<path>``). Run-specific fields (timestamps, wall-clock / GPU seconds) are
ignored; every other difference is reported by key path. Also records, per file, whether ``code_hash`` now equals the hash of
the current tracked code (the refresh asked for in P1.7); the official-test probe audit is deliberately NOT regenerated (L5),
so it keeps its original ``code_hash`` and is reported as such.

Why: "every number is produced by code" is only true if running the code again gives the same numbers.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT

RUN_ID = "P1-REP-001"
OUT_NAME = "p1_reproducibility_check.json"
TEST_AUDIT = "p1_probe_test_audit.json"
# keys (any depth, inside `metrics`) that hold wall-clock or GPU seconds
IGNORE_KEY = re.compile(r"(^|_)(runtime|elapsed|gpu_time|gpu_seconds|seconds|timestamp|time_s|duration)(_|$)|_s$", re.I)


def diff(a: Any, b: Any, path: str = "") -> list[str]:
    """Key paths where ``a`` and ``b`` differ (ignored keys skipped; lists compared element-wise; floats exactly)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b)):
            if IGNORE_KEY.search(str(k)):
                continue
            p = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append(p + " (missing on one side)")
            else:
                out += diff(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} (length {len(a)} vs {len(b)})"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def committed(rel: str) -> dict | None:
    """The JSON at git HEAD, or None if the file is not tracked yet."""
    r = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=REPO_ROOT, capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def run(cfg: dict) -> dict:
    """Compare all p1_*.json (except the check itself) with HEAD, write and return the result."""
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    now_hash = compute_code_hash()
    files: dict[str, dict] = {}
    for p in sorted(mdir.glob("p1_*.json")):
        if p.name == OUT_NAME:
            continue
        rel = str(p.relative_to(REPO_ROOT))
        new, old = json.loads(p.read_text()), committed(rel)
        rec: dict[str, Any] = {"code_hash_current": new.get("code_hash") == now_hash}
        if old is None:
            rec.update(identical=None, status="new file (no committed version to compare)", differing_keys=[])
        else:
            keys = diff(old.get("metrics"), new.get("metrics"))
            rec.update(
                identical=not keys,
                differing_keys=keys,
                status="regenerated"
                if p.name != TEST_AUDIT
                else "not regenerated (L5: one official-test evaluation per configuration)",
            )
        if p.name == TEST_AUDIT:
            rec["note"] = (
                "keeps its original code_hash by design; its metrics were produced once by the code at that hash"
            )
        files[p.name] = rec
    cmp_ = [r for r in files.values() if r["identical"] is not None]
    metrics = {
        "compared_against": "git HEAD version of each file (`git show HEAD:<path>`), `metrics` section only",
        "ignored_key_pattern": IGNORE_KEY.pattern,
        "n_files": len(files),
        "n_compared": len(cmp_),
        "n_identical": sum(1 for r in cmp_ if r["identical"]),
        "all_identical": all(r["identical"] for r in cmp_),
        "current_code_hash": now_hash,
        "code_hash_refreshed_all_except_test_audit": all(
            r["code_hash_current"] for n, r in files.items() if n != TEST_AUDIT
        ),
        "files": files,
    }
    write_metrics_json(
        mdir / OUT_NAME,
        run_id=RUN_ID,
        phase=1,
        task="REP",
        cfg=cfg,
        metrics=metrics,
        artifacts=[f"reports/metrics/{n}" for n in files],
    )
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    m = run(load_config(ap.parse_args().config))
    print(
        f"compared {m['n_compared']}, identical {m['n_identical']}, all_identical={m['all_identical']}, code_hash refreshed={m['code_hash_refreshed_all_except_test_audit']}"
    )
    for n, r in m["files"].items():
        if r["identical"] is False:
            print("DIFF", n, r["differing_keys"][:10])


if __name__ == "__main__":
    main()
