"""D-018 item 2: list the images that carry two different tumor labels for the same picture.
``python -m btmri.audit.label_conflicts`` -> data/processed/label_conflicts.csv

A label conflict = a tier-1 pair (NCC >= threshold, max over D4, D-005) whose two images have different class codes: the
same slice appears under two labels, so at least one label is wrong or the slice is ambiguous. Both members of every such pair
go into the CSV; D-018 excludes them from training, dev folds, internal-test and clean sets (P2 does that; nothing is removed here).
Built from dup_pairs_t1.parquet and metadata.parquet by this script, never by hand. Exits non-zero (STOP and ask) unless the
count is exactly 6 rows (3 pairs), the number expected by the Director.

``transform`` is the D4 transform that maps the PARTNER onto this image (for the second member of a stored pair it is the
inverse of the stored one; reflections are their own inverse).
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from btmri.audit.ncc import INVERSE
from btmri.utils.metrics_io import load_config, repo_path

COLUMNS = [
    "basename",
    "split",
    "folder_label",
    "class_code",
    "plane_code",
    "partner_basename",
    "partner_class_code",
    "ncc",
    "transform",
    "pil_mode",
]
EXPECTED_ROWS = 6


def build(pairs: pd.DataFrame, meta: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Two rows (one per member) for every cross-class pair at NCC >= threshold, sorted by basename."""
    mi = meta.set_index("basename")
    rows = []
    for r in pairs[(pairs["ncc"] >= threshold) & pairs["cross_class"]].itertuples():
        for me, other, tr in (
            (r.basename_a, r.basename_b, r.transform),
            (r.basename_b, r.basename_a, INVERSE[r.transform]),
        ):
            m = mi.loc[me]
            rows.append(
                {
                    "basename": me,
                    "split": m["split"],
                    "folder_label": m["folder_label"],
                    "class_code": m["class_code"],
                    "plane_code": m["plane_code"],
                    "partner_basename": other,
                    "partner_class_code": mi.at[other, "class_code"],
                    "ncc": float(r.ncc),
                    "transform": tr,
                    "pil_mode": m["pil_mode"],
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("basename").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    pdir = repo_path(cfg["paths"]["processed_dir"])
    df = build(
        pd.read_parquet(pdir / "dup_pairs_t1.parquet"),
        pd.read_parquet(repo_path(cfg["metadata"]["parquet"])),
        cfg["duplicates"]["locked_threshold"],
    )
    out = pdir / "label_conflicts.csv"
    df.to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out}: {len(df)} rows")
    if len(df) != EXPECTED_ROWS:
        print(f"STOP: expected {EXPECTED_ROWS} rows, found {len(df)} -> QUESTION to the Director", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
