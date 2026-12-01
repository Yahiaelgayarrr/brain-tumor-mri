"""P2.7 reproducibility check. ``python -m btmri.audit.p2_repro_check --stage snapshot|compare``

``snapshot`` (first step of ``make p2-reproduce``) records the sha256 of the split / exclusion files and of the ``split_group`` /
``split_group_all`` value columns BEFORE the chain runs. ``compare`` (last step) re-hashes them and compares, for every
``reports/metrics/p2_*.json`` that the chain regenerated, the ``metrics`` section with the version committed at git HEAD. Run-specific
fields (timestamps, seconds) are ignored; every other difference is listed by key path. Files the chain deliberately does not
regenerate (the official probe audit, L5) are reported as such. A difference in any split / exclusion hash is a STOP (exit 2).

Why: "every number is produced by code" is only true if running the code again gives the same numbers and the same splits.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from btmri.audit.repro_check import IGNORE_KEY, committed, diff
from btmri.preprocessing.split_groups_all import col_hash
from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json
from btmri.utils.paths import REPO_ROOT

RUN_ID = "P2-REP-001"
OUT_NAME = "p2_reproducibility_check.json"
SNAP = "data/processed/p2_hashes_before.json"
CSVS = ["exclusions.csv", "folds.csv", "internal_test.csv", "clean_test_t1.csv", "clean_test_t2.csv"]
NOT_REGENERATED = {
    "p2_probe_test_audit.json": "official-test audit: one scoring per configuration (CLAUDE.md L5); keeps its original provenance by design"
}
# Predictions / parquet side files are compared by the `metrics` of their JSON, not byte-wise.


def hashes(cfg: dict) -> dict[str, Any]:
    """sha256 of the five split/exclusion CSVs and of the two group columns of ``metadata.parquet``."""
    d = repo_path(cfg["paths"]["processed_dir"])
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    return {
        "csv": {n: sha256_file(d / n) for n in CSVS},
        "group_columns": {c: col_hash(meta[c]) for c in ("split_group", "split_group_all")},
    }


def recorded_hashes() -> dict[str, Any]:
    """The hashes the committed P2.7 check recorded: the "before" state when nothing has been built yet."""
    rec = json.loads((repo_path("reports/metrics") / OUT_NAME).read_text())["metrics"]["split_and_exclusion_files"]
    return {
        "csv": {n: rec[n]["after"] for n in CSVS},
        "group_columns": {c: rec[f"{c} (value hash)"]["after"] for c in ("split_group", "split_group_all")},
    }


def snapshot(cfg: dict) -> None:
    """Write the pre-chain hashes (git-ignored) plus the time, so `compare` can tell which JSONs were regenerated.

    On a fresh clone the split files do not exist yet (P7.2): the committed P2.7 hashes are the reference then, so `compare`
    still checks the rebuilt files against the original ones.
    """
    import time

    built = all((repo_path(cfg["paths"]["processed_dir"]) / n).exists() for n in CSVS)
    out = {
        "time": time.time(),
        "source": "current files" if built else f"committed {OUT_NAME}",
        **(hashes(cfg) if built else recorded_hashes()),
    }
    print("snapshot source:", out["source"])
    repo_path(SNAP).write_text(json.dumps(out, indent=1))
    print("snapshot written:", SNAP)


def compare(cfg: dict) -> int:
    """Write ``p2_reproducibility_check.json``; return 2 if a split/exclusion hash changed, else 0."""
    before = json.loads(repo_path(SNAP).read_text())
    after = hashes(cfg)
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    ref_splits = (committed("reports/metrics/p2_splits.json") or {}).get("metrics", {}).get("output_sha256", {})
    frozen = cfg.get("ct_screen", {}).get("frozen_group_hashes", {})
    split_files: dict[str, dict] = {}
    for n in CSVS:
        rec = {"before": before["csv"][n], "after": after["csv"][n], "identical": before["csv"][n] == after["csv"][n]}
        if n in ref_splits:
            rec["committed_reference"] = {
                "source": "reports/metrics/p2_splits.json metrics.output_sha256",
                "sha256": ref_splits[n],
                "identical": ref_splits[n] == after["csv"][n],
            }
        split_files[n] = rec
    for c in ("split_group", "split_group_all"):
        rec = {
            "before": before["group_columns"][c],
            "after": after["group_columns"][c],
            "identical": before["group_columns"][c] == after["group_columns"][c],
        }
        if c in frozen:
            rec["committed_reference"] = {
                "source": "configs/splits.yaml ct_screen.frozen_group_hashes",
                "sha256": frozen[c],
                "identical": frozen[c] == after["group_columns"][c],
            }
        split_files[c + " (value hash)"] = rec
    now_hash = compute_code_hash()
    files: dict[str, dict] = {}
    for p in sorted(mdir.glob("p2_*.json")):
        if p.name == OUT_NAME:
            continue
        rel = str(p.relative_to(REPO_ROOT))
        new, old = json.loads(p.read_text()), committed(rel)
        rec: dict[str, Any] = {"code_hash_current": new.get("code_hash") == now_hash, "git_dirty": new.get("git_dirty")}
        if p.name in NOT_REGENERATED:
            rec.update(
                regenerated=False,
                identical=None,
                first_differing_key=None,
                differing_keys=[],
                note=NOT_REGENERATED[p.name],
            )
        elif old is None:
            rec.update(
                regenerated=True,
                identical=None,
                first_differing_key=None,
                differing_keys=[],
                note="new file, no committed version",
            )
        else:
            regen = p.stat().st_mtime >= before["time"]
            keys = diff(old.get("metrics"), new.get("metrics")) if regen else []
            rec.update(
                regenerated=regen,
                identical=(not keys) if regen else None,
                first_differing_key=keys[0] if keys else None,
                differing_keys=keys[:50],
                n_differing_keys=len(keys),
                note="" if regen else "not touched by the chain",
            )
        files[p.name] = rec
    cmp_ = [r for r in files.values() if r["identical"] is not None]
    splits_ok = all(
        r["identical"] and r.get("committed_reference", {"identical": True})["identical"] for r in split_files.values()
    )
    metrics = {
        "compared_against": "git HEAD version of each file (`git show HEAD:<path>`), `metrics` section only",
        "ignored_key_pattern": IGNORE_KEY.pattern,
        "split_and_exclusion_files": split_files,
        "all_split_and_exclusion_files_identical": splits_ok,
        "n_files": len(files),
        "n_compared": len(cmp_),
        "n_identical": sum(1 for r in cmp_ if r["identical"]),
        "all_compared_identical": all(r["identical"] for r in cmp_),
        "current_code_hash": now_hash,
        "files": files,
        "explanations": {},
    }
    write_metrics_json(
        mdir / OUT_NAME,
        run_id=RUN_ID,
        phase=2,
        task="REP",
        cfg=cfg,
        metrics=metrics,
        artifacts=[f"reports/metrics/{n}" for n in files],
    )
    print(f"split/exclusion files identical: {splits_ok}; compared {len(cmp_)}, identical {metrics['n_identical']}")
    for n, r in files.items():
        if r["identical"] is False:
            print("DIFF", n, r["first_differing_key"], f"(+{r['n_differing_keys'] - 1} more)")
    return 0 if splits_ok else 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["snapshot", "compare"], required=True)
    ap.add_argument("--config", default="configs/splits.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.stage == "snapshot":
        snapshot(cfg)
    else:
        sys.exit(compare(cfg))


if __name__ == "__main__":
    main()
