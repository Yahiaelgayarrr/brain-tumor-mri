"""P2.1 tests: exclusions.csv, plane_label_noisy, exact-duplicate drop flags (D-019). Skipped if P2.1 has not been built."""
import pandas as pd
import pytest

from btmri.preprocessing import exclusions as ex
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/preprocess.yaml")
PROC = repo_path(CFG["paths"]["processed_dir"])
pytestmark = pytest.mark.skipif(not (PROC / "exclusions.csv").exists() or "dedup_drop" not in pd.read_parquet(PROC / "metadata.parquet").columns,
                                reason="run `make exclusions` first")


@pytest.fixture(scope="module")
def meta():
    return pd.read_parquet(PROC / "metadata.parquet")


@pytest.fixture(scope="module")
def excl():
    return pd.read_csv(PROC / "exclusions.csv")


def test_exclusions_ten_unique_valid_rows(meta, excl):
    assert len(excl) == 10 and excl["basename"].is_unique
    assert set(excl["reason"]) <= {"label_conflict", "non_mri_ct"}
    assert excl["basename"].isin(meta["basename"]).all()
    assert (excl["split"] == "train").sum() == 6 and (excl["split"] == "test").sum() == 4
    assert excl.groupby(["split", "reason"]).size().to_dict() == {("test", "label_conflict"): 2, ("test", "non_mri_ct"): 2,
                                                                  ("train", "label_conflict"): 4, ("train", "non_mri_ct"): 2}
    assert excl["evidence"].str.len().gt(0).all()


def test_metadata_columns_and_flags(meta, excl):
    assert len(meta) == 6000 and list(meta.columns[53:59]) == ex.NEW_COLS   # later P2 tasks append after these
    assert set(meta.loc[meta["is_excluded"], "basename"]) == set(excl["basename"])
    assert int(meta["plane_label_noisy"].sum()) == 43


def test_dedup_groups_have_one_keeper(meta):
    g = meta[meta["dedup_group"].notna()]
    assert len(g) > 0
    keepers = g[~g["dedup_drop"]].groupby("dedup_group").size()
    assert (keepers == 1).all() and set(keepers.index) == set(g["dedup_group"])
    k = g[~g["dedup_drop"]].set_index("dedup_group")
    for r in g[g["dedup_drop"]].itertuples():
        assert r.dedup_kept_basename == k.at[r.dedup_group, "basename"]
        assert k.at[r.dedup_group, "index"] < r.index                      # keep first by index
    assert meta.loc[~meta["dedup_drop"], "dedup_kept_basename"].isna().all()


def test_dropped_only_official_train_never_excluded(meta):
    d = meta[meta["dedup_drop"]]
    assert (d["split"] == "train").all() and not d["is_excluded"].any()
    assert not meta[meta["is_excluded"]]["dedup_group"].notna().any()
    assert not meta[meta["split"] == "test"]["dedup_drop"].any()


def test_groups_single_class_single_cluster(meta):
    g = meta[meta["dedup_group"].notna()].groupby("dedup_group")
    assert (g["class_code"].nunique() == 1).all()
    assert (g["dup_cluster_t1"].nunique() == 1).all()


def test_train_arithmetic(meta):
    tr = meta[meta["split"] == "train"]
    assert len(tr) == tr["is_excluded"].sum() + tr["dedup_drop"].sum() + (~tr["is_excluded"] & ~tr["dedup_drop"]).sum() == 5000


def test_union_groups_tiny():
    assert ex.union_groups(6, [[0, 1]], [[1, 2], [4, 5]]) == [[0, 1, 2], [4, 5]]
    assert ex.groups_of(pd.Series(["a", "b", "a", "c", "b"])) == [[0, 2], [1, 4]]


def test_builder_is_idempotent(meta, excl):
    before_cols = meta[ex.NEW_COLS].copy()
    before_csv = (PROC / "exclusions.csv").read_bytes()
    ex.run(CFG)
    assert (PROC / "exclusions.csv").read_bytes() == before_csv
    after = pd.read_parquet(PROC / "metadata.parquet")
    assert list(after.columns) == list(meta.columns)
    pd.testing.assert_frame_equal(after[ex.NEW_COLS], before_cols)
