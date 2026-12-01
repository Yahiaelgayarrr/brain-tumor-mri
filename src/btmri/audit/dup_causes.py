"""P1.3 causes of near-duplicates (run P1-AUD-007). ``python -m btmri.audit.dup_causes``
-> reports/metrics/p1_dup_causes.json

Why: a duplicate has a cause, and the cause decides what to do. A flipped copy points at mirror augmentation upstream;
a cross-class pair is a label conflict (one of the two labels is wrong or the slice is ambiguous); same pixels with a
different size / mode / JPEG table point at a re-export of the same slice.

Cause categories (mutually exclusive, first match wins):
1. exact byte copy            - identical file sha256
2. pixel-identical re-encode  - identical decoded grayscale pixels, different bytes
3. mirrored / rotated copy    - best transform is not the identity
4. same pixels, different file properties - identity transform, NCC >= 0.995, size / mode / JPEG table differ
5. near-identical, identity   - identity transform, everything else (possible adjacent slice or re-crop)
"""

from __future__ import annotations

import argparse
from itertools import combinations_with_replacement

import pandas as pd

from btmri.audit.duplicates import PAIR_TYPES
from btmri.data.labels import CLASS_CODES, PLANE_CODES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CATS = (
    "exact_byte_copy",
    "pixel_identical_reencode",
    "mirrored_or_rotated_copy",
    "same_pixels_different_file_properties",
    "near_identical_identity_transform",
)


def categorise(p: pd.DataFrame) -> pd.Series:
    """Cause category per pair (see module docstring)."""
    meta_differs = ~(p["same_size"] & p["same_mode"] & p["same_qt_hash"])
    return (
        pd.Series(pd.NA, index=p.index, dtype="object")
        .mask(p["sha_equal"], CATS[0])
        .mask(p["pixel_equal"] & ~p["sha_equal"], CATS[1])
        .pipe(lambda s: s.where(s.notna(), None))
        .pipe(lambda s: s.mask(s.isna() & (p["transform"] != "id"), CATS[2]))
        .pipe(lambda s: s.mask(s.isna() & (p["ncc"] >= 0.995) & meta_differs, CATS[3]))
        .pipe(lambda s: s.mask(s.isna(), CATS[4]))
    )


def by_type(df: pd.DataFrame) -> dict:
    return {**{k: int((df["pair_type"] == k).sum()) for k in PAIR_TYPES}, "total": len(df)}


def one_threshold(p: pd.DataFrame, t: float, cap: int = 200) -> dict:
    sub = p[p["ncc"] >= t].copy()
    sub["cause"] = categorise(sub)
    key = lambda a, b: "-".join(sorted((a, b)))  # noqa: E731
    cm = sub.apply(lambda r: key(r["class_a"], r["class_b"]), axis=1).value_counts()
    pm = sub.apply(lambda r: key(r["plane_a"], r["plane_b"]), axis=1).value_counts()
    fields = [
        "basename_a",
        "basename_b",
        "ncc",
        "transform",
        "pair_type",
        "split_a",
        "split_b",
        "class_a",
        "class_b",
        "plane_a",
        "plane_b",
    ]
    cc, cp = sub[sub["cross_class"]], sub[sub["cross_plane"]]
    return {
        "threshold": t,
        "n_pairs": by_type(sub),
        "transform_distribution": {
            tr: by_type(sub[sub["transform"] == tr]) for tr in sorted(sub["transform"].unique())
        },
        "class_pair_matrix": {
            f"{a}-{b}": int(cm.get(key(a, b), 0)) for a, b in combinations_with_replacement(CLASS_CODES, 2)
        },
        "plane_pair_matrix": {
            f"{a}-{b}": int(pm.get(key(a, b), 0)) for a, b in combinations_with_replacement(PLANE_CODES, 2)
        },
        "cross_class_pairs": {"n": len(cc), "pairs": cc.sort_values("ncc", ascending=False)[fields].to_dict("records")},
        "cross_plane_pairs": {
            "n": len(cp),
            "listed": min(len(cp), cap),
            "pairs": cp.sort_values("ncc", ascending=False)[fields].head(cap).to_dict("records"),
        },
        "cause_categories": {c: by_type(sub[sub["cause"] == c]) for c in CATS},
        "ncc_range_by_cause": {
            c: (
                [float(sub.loc[sub["cause"] == c, "ncc"].min()), float(sub.loc[sub["cause"] == c, "ncc"].max())]
                if (sub["cause"] == c).any()
                else None
            )
            for c in CATS
        },
        "same_class_share_of_pairs": float((~sub["cross_class"]).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    pairs = pd.read_parquet(repo_path(cfg["paths"]["processed_dir"]) / "dup_pairs_t1.parquet")
    metrics = {
        "cause_definitions": __doc__.split("Cause categories")[1].strip(),
        "by_threshold": {f"{t}": one_threshold(pairs, t) for t in cfg["duplicates"]["candidates"]},
    }
    for t, r in metrics["by_threshold"].items():
        assert sum(v["total"] for v in r["cause_categories"].values()) == r["n_pairs"]["total"], (
            "causes must partition the pairs"
        )
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_dup_causes.json",
        run_id="P1-AUD-007",
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=["data/processed/dup_pairs_t1.parquet"],
    )
    print("wrote p1_dup_causes.json")


if __name__ == "__main__":
    main()
