"""P2.1b class-share effect of the exclusions (run P2-PRE-004 -> reports/metrics/p2_exclusion_effect.json).

``python -m btmri.preprocessing.exclusion_effect --config configs/preprocess.yaml``  (``make exclusion-effect``)

Why: removing 63 images from the official-train side is not class-neutral (57 of them are no-tumor), so the headline finding needs the
per-class counts and shares before (all 5,000 official-train images) and after (the dev pool = train minus excluded minus exact-duplicate
drops), the binary tumor/no-tumor share, and a check that the projected internal-test (pool / 5, D-018) keeps >= 150 images per class.
Only official-train rows are used; the official test is not touched.
"""

from __future__ import annotations

import argparse

import pandas as pd

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CLASSES = ("gl", "me", "pi", "no")


def shares(counts: dict[str, int]) -> dict:
    n = sum(counts.values())
    tumor = sum(v for k, v in counts.items() if k != "no")
    return {
        "n": n,
        "per_class": {c: {"n": counts[c], "pct": 100 * counts[c] / n} for c in CLASSES},
        "binary": {
            "tumor": {"n": tumor, "pct": 100 * tumor / n},
            "no_tumor": {"n": counts["no"], "pct": 100 * counts["no"] / n},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    cfg = load_config(ap.parse_args().config)
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    tr = meta[meta["split"] == "train"]
    cnt = lambda d: {c: int((d["class_code"] == c).sum()) for c in CLASSES}  # noqa: E731
    before, after_ex = shares(cnt(tr)), shares(cnt(tr[~tr["is_excluded"]]))
    pool = tr[~tr["is_excluded"] & ~tr["dedup_drop"]]
    after = shares(cnt(pool))
    folds = 5
    proj = {c: after["per_class"][c]["n"] / folds for c in CLASSES}
    delta = {c: after["per_class"][c]["pct"] - before["per_class"][c]["pct"] for c in CLASSES}
    m = {
        "before_all_official_train": before,
        "after_exclusions_only": after_ex,
        "after_pool": after,
        "delta_pct_points_per_class_before_to_pool": delta,
        "delta_pct_points_no_tumor_binary": after["binary"]["no_tumor"]["pct"] - before["binary"]["no_tumor"]["pct"],
        "excluded_train_by_class_reason": {
            f"{c}/{r}": int(v)
            for (c, r), v in tr[tr["is_excluded"]].groupby(["class_code", "exclusion_reason"]).size().items()
        },
        "projected_internal_test_per_class": {
            "divisor": folds,
            "note": "pool class count / 5 (one fifth of the pool, D-018); a projection, the split is built in P2.4",
            "per_class": proj,
            "min_per_class": min(proj.values()),
            "all_at_least_150": all(v >= 150 for v in proj.values()),
        },
        "definitions": {
            "before": "official-train 5,000 images",
            "after_pool": "official train minus excluded (73-row exclusions.csv, train side) minus exact-duplicate drops",
        },
    }
    assert m["projected_internal_test_per_class"]["all_at_least_150"], "projected internal-test < 150 for a class: STOP"
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_exclusion_effect.json",
        run_id="P2-PRE-004",
        phase=2,
        task="PRE",
        cfg=cfg,
        split="official_train",
        artifacts=["data/processed/exclusions.csv", "data/processed/metadata.parquet"],
        metrics=m,
    )
    print(
        "no-tumor share:",
        f"{before['per_class']['no']['pct']:.2f}% -> {after['per_class']['no']['pct']:.2f}%",
        "| pool",
        after["n"],
        "| projected internal-test min/class",
        min(proj.values()),
    )
    print({c: f"{before['per_class'][c]['n']}->{after['per_class'][c]['n']}" for c in CLASSES})


if __name__ == "__main__":
    main()
