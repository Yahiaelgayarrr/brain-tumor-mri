"""P2.4 leakage test suite (CLAUDE.md L1-L3, D-018, D-006, D-007). Real-data tests run on the files `make splits` writes.

Two kinds of tests: (1) the group-id level (what the split promises) and (2) the EDGE level, recomputed from the pair files and the
tier-2 features, which does not trust `split_group` at all. A synthetic test proves the edge audit can actually fail.
"""
import hashlib

import numpy as np
import pandas as pd
import pytest

from btmri.data import splits as S
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/splits.yaml")
PROC = repo_path(CFG["paths"]["processed_dir"])
META_P = repo_path(CFG["paths"]["metadata_parquet"])
FILES = ["internal_test.csv", "folds.csv", "clean_test_t1.csv", "clean_test_t2.csv"]
built = META_P.exists() and "role" in pd.read_parquet(META_P).columns and all((PROC / f).exists() for f in FILES)
real = pytest.mark.skipif(not built, reason="run `make splits` first")
TOL = CFG["splits"]["balance_tol_pp"]


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    return pd.read_parquet(META_P)


@pytest.fixture(scope="module")
def lists() -> dict[str, pd.DataFrame]:
    return {f.removesuffix(".csv"): pd.read_csv(PROC / f) for f in FILES}


def _shares(df: pd.DataFrame, col: str = "class_code") -> pd.Series:
    return df[col].value_counts(normalize=True).reindex(S.CLASSES if col == "class_code" else S.PLANES).fillna(0.0)


# ------------------------------------------------------------------ unit tests on synthetic data (always run)
def test_grouped_folds_keep_groups_whole_and_cover_all_rows():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"basename": [f"b{i:04d}" for i in range(600)], "class_code": rng.choice(list(S.CLASSES), 600),
                       "split_group": [f"g{i // 3}" for i in range(600)]})
    f = S.grouped_folds(df, 5, 42)
    assert set(f) == set(range(5))
    assert (pd.Series(f).groupby(df["split_group"]).nunique() == 1).all()
    assert (f == S.grouped_folds(df, 5, 42)).all()                     # deterministic


def test_share_table_l1_and_delta_on_a_hand_computed_example():
    a = pd.DataFrame({"class_code": ["gl"] * 2 + ["me"] * 2})
    b = pd.DataFrame({"class_code": ["gl"] * 1 + ["me"] * 3})
    ta, tb = S.share_table(a, "class_code", S.CLASSES), S.share_table(b, "class_code", S.CLASSES)
    assert ta["gl"] == {"n": 2, "share": 0.5} and ta["no"]["share"] == 0.0
    assert S.l1(ta, tb) == pytest.approx(0.5)                          # |0.5-0.25| + |0.5-0.75|
    assert S.max_abs_delta_pp(ta, tb) == pytest.approx(25.0)


def test_guarded_loaders_need_final_true(tmp_path):
    pd.DataFrame({"basename": ["a"], "class_code": ["gl"]}).to_csv(tmp_path / "internal_test.csv", index=False)
    pd.DataFrame({"basename": ["a"], "class_code": ["gl"]}).to_csv(tmp_path / "clean_test_t1.csv", index=False)
    with pytest.raises(PermissionError, match="L1"):
        S.load_internal_test(processed_dir=tmp_path)
    with pytest.raises(PermissionError, match="L5"):
        S.load_clean_test(1, processed_dir=tmp_path)
    with pytest.raises(PermissionError):
        S.load_official_test(processed_dir=tmp_path)
    assert len(S.load_internal_test(final=True, processed_dir=tmp_path)) == 1    # the gate opens only on request
    assert len(S.load_clean_test(1, final=True, processed_dir=tmp_path)) == 1


@pytest.mark.data
@real
def test_load_internal_test_without_final_raises_on_the_real_files():
    with pytest.raises(PermissionError):
        S.load_internal_test()
    with pytest.raises(PermissionError):
        S.load_internal_test(final=False)
    for tier in (1, 2):
        with pytest.raises(PermissionError):
            S.load_clean_test(tier)
    with pytest.raises(PermissionError):
        S.load_official_test()


# ------------------------------------------------------------------ group-id level
@pytest.mark.data
@real
def test_no_split_group_in_more_than_one_dev_fold(lists):
    assert (lists["folds"].groupby("split_group")["fold"].nunique() == 1).all()


@pytest.mark.data
@real
def test_no_split_group_spans_dev_and_internal_test(lists):
    assert not set(lists["folds"]["split_group"]) & set(lists["internal_test"]["split_group"])


@pytest.mark.data
@real
def test_sets_are_disjoint_and_folds_csv_is_dev_only(meta, lists):
    dev, it = set(lists["folds"]["basename"]), set(lists["internal_test"]["basename"])
    off = set(meta.loc[meta["split"] == "test", "basename"])
    assert not dev & it and not (off & (dev | it))
    assert set(meta.loc[meta["role"] == "dev", "basename"]) == dev                                    # folds.csv contains only dev rows
    assert set(meta.loc[meta["role"] == "internal_test", "basename"]) == it
    assert set(lists["folds"]["fold"]) == set(range(5)) and meta.loc[meta["role"] != "dev", "fold"].isna().all()
    assert dev | it <= set(meta.loc[meta["split"] == "train", "basename"])                          # only official-train images are modelling images


@pytest.mark.data
@real
def test_no_excluded_or_dropped_image_in_modelling_sets_or_clean_lists(meta, lists):
    bad = set(meta.loc[meta["is_excluded"] | meta["dedup_drop"], "basename"])
    for k in ("folds", "internal_test"):
        assert not bad & set(lists[k]["basename"]), k
    ex = set(meta.loc[meta["is_excluded"], "basename"])
    for k in ("clean_test_t1", "clean_test_t2"):
        assert not ex & set(lists[k]["basename"]), k
        assert set(lists[k]["basename"]) <= set(meta.loc[meta["split"] == "test", "basename"])
    assert set(meta.loc[meta["role"] == "excluded", "split"]) == {"train"}                             # test-side excluded rows are official_test, flagged
    assert meta.loc[(meta["split"] == "test") & meta["is_excluded"], "role"].eq("official_test").all()


@pytest.mark.data
@real
def test_internal_test_class_counts_and_balance(meta, lists):
    it, dev = lists["internal_test"], lists["folds"]
    assert (it["class_code"].value_counts() >= CFG["splits"]["min_class_internal_test"]).all() and it["class_code"].nunique() == 4
    assert (100 * (_shares(it) - _shares(dev)).abs()).max() <= TOL
    for k, f in dev.groupby("fold"):
        assert (100 * (_shares(f) - _shares(dev)).abs()).max() <= TOL, f"fold {k}"


@pytest.mark.data
@real
def test_counts_add_up(meta):
    tr, te = meta[meta["split"] == "train"], meta[meta["split"] == "test"]
    n = meta["role"].value_counts()
    assert n["dev"] + n["internal_test"] + n["excluded"] + n["dropped_duplicate"] == len(tr) == 5000
    assert (n["excluded"], n["dropped_duplicate"]) == (63, 38) and n["official_test"] == len(te) == 1000
    assert (~te["is_excluded"]).sum() == 990 and te["is_excluded"].sum() == 10
    assert meta["role"].isin(S.ROLES).all()
    assert n["dev"] + n["internal_test"] == CFG["splits"]["pool_expected"] == 4899


@pytest.mark.data
@real
def test_clean_lists_match_their_definition_and_t2_is_inside_t1(meta, lists):
    te, tr = meta[meta["split"] == "test"], meta[meta["split"] == "train"]
    t1 = te[~te["is_excluded"] & ~te["dup_cluster_t1u"].isin(set(tr["dup_cluster_t1u"]))]
    t2 = te[~te["is_excluded"] & ~te["split_group_all"].isin(set(tr["split_group_all"]))]
    assert sorted(t1["basename"]) == lists["clean_test_t1"]["basename"].tolist()
    assert sorted(t2["basename"]) == lists["clean_test_t2"]["basename"].tolist()
    assert set(lists["clean_test_t2"]["basename"]) <= set(lists["clean_test_t1"]["basename"])
    assert te.loc[te["clean_t1"].fillna(False).astype(bool), "basename"].tolist() == meta.loc[meta["clean_t1"].fillna(False).astype(bool), "basename"].tolist()
    assert meta.loc[meta["split"] == "train", ["clean_t1", "clean_t2"]].isna().all().all()


# ------------------------------------------------------------------ edge level (pair files + features, not group ids)
@pytest.mark.data
@real
def test_edge_level_no_link_between_dev_folds_or_dev_and_internal_test(meta):
    a = S.edge_audit_modelling(meta, CFG)
    for k in ("exact", "ncc_raw", "ncc_crop", "tier2"):
        assert a[k]["edges_dev_internal_test"] == 0 and a[k]["edges_between_dev_folds"] == 0, (k, a[k])
    assert a["ncc_raw"]["edges_inside_modelling_set"] > 0 and a["tier2"]["edges_inside_modelling_set"] > 0   # the audit is not vacuous


@pytest.mark.data
@real
def test_edge_audit_detects_a_planted_violation(meta):
    """Move one member of a linked dev pair to the internal-test: the audit must now report an edge."""
    m = meta.copy()
    ed = S._edges(m, CFG)["ncc_raw"]
    role = m["role"].to_numpy()
    sel = np.flatnonzero((role[ed[0]] == "dev") & (role[ed[1]] == "dev"))
    assert len(sel)
    b = ed[1][sel[0]]
    m["role"] = m["role"].astype(object)
    m.iloc[b, m.columns.get_loc("role")] = "internal_test"
    assert S.edge_audit_modelling(m, CFG)["ncc_raw"]["edges_dev_internal_test"] >= 1
    m2 = meta.copy()
    m2["fold"] = m2["fold"].astype(object)
    a_i = ed[0][sel[0]]
    m2.iloc[ed[1][sel[0]], m2.columns.get_loc("fold")] = (int(m2["fold"].iat[a_i]) + 1) % 5        # put the neighbour in another fold
    assert S.edge_audit_modelling(m2, CFG)["ncc_raw"]["edges_between_dev_folds"] >= 1


@pytest.mark.data
@real
def test_clean_lists_have_no_edge_to_official_train(meta):
    a = S.edge_audit_clean(meta, CFG)
    assert a["clean_t1_edges_to_official_train"] == 0, a                                              # tier-1: exact, raw/cropped NCC >= 0.98
    assert a["clean_t2_edges_total"] == 0, a                                                          # exact, NCC >= 0.93 raw/cropped, tier-2 >= 0.87


# ------------------------------------------------------------------ determinism
@pytest.mark.data
@real
def test_rebuild_in_a_temp_dir_gives_identical_csv_hashes(meta, tmp_path):
    base = meta.drop(columns=["role", "fold", "clean_t1", "clean_t2"])
    s = S.build_splits(base, CFG)
    h = S.write_lists(s, tmp_path)
    for f in FILES:
        assert h[f] == hashlib.sha256((PROC / f).read_bytes()).hexdigest(), f
    assert s.meta["role"].tolist() == meta["role"].tolist()
    assert s.meta["fold"].astype("float").fillna(-1).tolist() == meta["fold"].astype("float").fillna(-1).tolist()


@pytest.mark.data
def test_build_splits_stops_when_the_pool_is_wrong():
    """A pool that is not 4,899 must raise SplitCheckError (-> QUESTION), never silently continue."""
    if not built:
        pytest.skip("run `make splits` first")
    base = pd.read_parquet(META_P).drop(columns=["role", "fold", "clean_t1", "clean_t2"])
    base.loc[base.index[(base["split"] == "train") & ~base["is_excluded"] & ~base["dedup_drop"]][0], "is_excluded"] = True
    with pytest.raises(S.SplitCheckError, match="pool"):
        S.build_splits(base, CFG)
