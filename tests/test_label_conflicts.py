"""Tests for data/processed/label_conflicts.csv (D-018). Skipped if the data has not been built."""
import pandas as pd
import pytest

from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/audit.yaml")
CSV = repo_path(CFG["paths"]["processed_dir"]) / "label_conflicts.csv"
PAIRS = repo_path(CFG["paths"]["processed_dir"]) / "dup_pairs_t1.parquet"
pytestmark = pytest.mark.skipif(not (CSV.exists() and PAIRS.exists()), reason="run `make audit` first")
pytestmark = [pytestmark, pytest.mark.data]


def test_six_rows_with_partners_and_different_classes():
    df = pd.read_csv(CSV)
    assert len(df) == 6 and df["basename"].is_unique
    idx = df.set_index("basename")
    for r in df.itertuples():
        assert r.partner_basename in idx.index                       # each partner appears as a row
        assert idx.at[r.partner_basename, "partner_basename"] == r.basename
        assert r.class_code != r.partner_class_code                  # class codes differ within the pair
        assert idx.at[r.partner_basename, "class_code"] == r.partner_class_code


def test_every_row_is_a_pair_at_or_above_threshold():
    df = pd.read_csv(CSV)
    p = pd.read_parquet(PAIRS)
    hi = p[p["ncc"] >= CFG["duplicates"]["locked_threshold"]]
    keys = set(zip(hi["basename_a"], hi["basename_b"])) | set(zip(hi["basename_b"], hi["basename_a"]))
    assert all((r.basename, r.partner_basename) in keys for r in df.itertuples())
    assert (df["ncc"] >= CFG["duplicates"]["locked_threshold"]).all()
