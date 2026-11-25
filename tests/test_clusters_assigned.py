"""Tests on the generated tier-1 cluster assignment (skipped if the data has not been built)."""
import pandas as pd
import pytest

from btmri.audit.assign_clusters import NEW, assign
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/audit.yaml")
META = repo_path(CFG["metadata"]["parquet"])
PAIRS = repo_path(CFG["paths"]["processed_dir"]) / "dup_pairs_t1.parquet"
pytestmark = pytest.mark.skipif(not (META.exists() and PAIRS.exists()), reason="run `make audit` first")


@pytest.fixture(scope="module")
def data():
    m = pd.read_parquet(META)
    if "dup_cluster_t1" not in m:
        pytest.skip("assign_clusters has not run")
    return m, pd.read_parquet(PAIRS)


def test_every_row_has_cluster_and_rows_unchanged(data):
    m, _ = data
    assert len(m) == 6000 and m["dup_cluster_t1"].notna().all()
    assert all(c in m.columns for c in NEW)


def test_exact_pairs_share_cluster(data):
    m, p = data
    c = m["dup_cluster_t1"].to_numpy()
    ex = p[p["sha_equal"] | p["pixel_equal"]]
    assert len(ex) > 0 and (c[ex["idx_a"]] == c[ex["idx_b"]]).all()


def test_pairs_at_or_above_threshold_share_cluster(data):
    m, p = data
    c = m["dup_cluster_t1"].to_numpy()
    hi = p[p["ncc"] >= CFG["duplicates"]["locked_threshold"]]
    assert len(hi) > 0 and (c[hi["idx_a"]] == c[hi["idx_b"]]).all()


def test_cluster_sizes_and_flags_recompute(data):
    m, _ = data
    size = m.groupby("dup_cluster_t1")["dup_cluster_t1"].transform("size")
    assert (size == m["dup_cluster_t1_size"]).all()
    g = m.groupby("dup_cluster_t1")["split"]
    assert (g.transform(lambda s: (s == "train").any()) == m["dup_cluster_t1_has_train"]).all()
    assert (m["dup_cluster_t1_spans_splits"] == (m["dup_cluster_t1_has_train"] & m["dup_cluster_t1_has_test"])).all()
    assert m.loc[m["split"] == "train", "test_has_train_match_t1"].isna().all()
    assert m.loc[m["split"] == "test", "test_has_train_match_t1"].notna().all()


P2_COLS = ["is_excluded", "exclusion_reason", "plane_label_noisy", "dedup_group", "dedup_drop", "dedup_kept_basename"]


def test_assign_is_idempotent_on_existing_columns(data):
    m, _ = data
    m = m.drop(columns=[c for c in P2_COLS if c in m.columns])  # P2.1 appends columns after the 53 P1 ones; this test is about P1 only
    d = repo_path(CFG["paths"]["processed_dir"])
    again = assign(m, pd.read_parquet(d / "dup_clusters_t1_candidates.parquet"), pd.read_parquet(d / "dup_nn_t1.parquet"), 0.98)
    assert again.equals(m)
