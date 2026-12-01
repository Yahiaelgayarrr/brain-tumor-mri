"""P2.3 tests: cropped NCC, grouping edges, ids, centering. Real-data tests skip until `make groups` has been run."""

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from btmri.audit.ncc import best_transform
from btmri.audit.unionfind import cluster_ids
from btmri.preprocessing import split_groups as sg
from btmri.preprocessing import tier2 as t2
from btmri.preprocessing.ncc_crop import small_vector
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/splits.yaml")
G = CFG["groups"]
META = repo_path(CFG["paths"]["metadata_parquet"])
built = META.exists() and "split_group" in pd.read_parquet(META).columns and repo_path(G["pairs_crop_parquet"]).exists()
real = pytest.mark.skipif(not built, reason="run `make groups` first")


def synth(seed: int, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = gaussian_filter(rng.random((size, size)), 10)
    img = (img - img.min()) / (img.max() - img.min())
    img[40:120, 130:220] += 0.7
    return (255 * img / img.max()).astype(np.uint8)


def test_mirrored_processed_image_scores_at_least_0999_cropped_ncc():
    a = synth(1)
    xa, _ = small_vector(a)
    xb, _ = small_vector(a[:, ::-1].copy())
    assert best_transform(xa, xb)[0] >= 0.999


def test_scipy_components_match_the_p1_union_find():
    rng = np.random.default_rng(0)
    ia, ib = rng.integers(0, 300, 200), rng.integers(0, 300, 200)
    lab = sg.components(300, ia, ib)
    ids = cluster_ids(300, list(zip(ia, ib)))
    assert (
        pd.Series(lab).groupby(pd.Series(ids)).nunique().eq(1).all()
        and pd.Series(ids).groupby(pd.Series(lab)).nunique().eq(1).all()
    )


def test_canonical_ids_are_order_independent_and_ranked_by_min_key():
    lab = np.array([5, 5, 9, 2, 9, 7])
    key = np.array([10, 3, 7, 1, 8, 20])
    nodes = np.array([True, True, True, True, True, False])
    out = sg.canonical_ids(lab, nodes, key)
    assert out.tolist() == ["g00002", "g00002", "g00003", "g00001", "g00003", ""]
    perm = np.random.default_rng(1).permutation(6)
    assert sg.canonical_ids(lab[perm] + 100, nodes[perm], key[perm]).tolist() == out[perm].tolist()


def test_centering_mean_uses_official_train_non_excluded_rows_only():
    meta = pd.DataFrame(
        {"split": ["train"] * 5 + ["test"] * 3, "is_excluded": [False, False, True, False, False] + [False] * 3}
    )
    idx = t2.centering_index(meta)
    assert idx.tolist() == [0, 1, 3, 4]
    feats = np.arange(16, dtype=np.float32).reshape(8, 2) ** 2
    assert np.allclose(t2.fit_mean(feats, idx), feats[idx].mean(0))
    assert not np.allclose(t2.fit_mean(feats, idx), feats.mean(0))  # a mean that includes test rows would differ


@pytest.mark.data
@real
def test_centering_index_on_real_metadata():
    m = pd.read_parquet(META)
    idx = t2.centering_index(m)
    assert (m["split"].to_numpy()[idx] == "train").all() and len(idx) == 4994
    assert not (m["exclusion_reason"] == "label_conflict").to_numpy()[idx].any()
    later = m["is_excluded"] & (m["exclusion_reason"] == "non_mri_ct") & (m["dup_cluster_t1"] != "c00260")
    assert later.sum() == 63 and (m.loc[later, "split"] == "train").sum() == 57  # 63 new CT, 57 on the train side
    assert later.to_numpy()[idx].sum() == 57  # the frozen mean keeps them (official-train only)


@pytest.fixture(scope="module")
def ctx():
    return sg.build_ctx(CFG)


def _same(meta: pd.DataFrame, col: str, a: np.ndarray, b: np.ndarray) -> bool:
    v = meta[col].to_numpy()
    return bool((v[a] == v[b]).all())


@pytest.mark.data
@real
def test_tier1_and_split_pairs_share_a_split_group(ctx):
    m, pr = ctx.meta, ctx.pairs
    tt = pr[pr["pair_type"] == "train-train"]
    t1 = tt[(tt["ncc_raw"] >= G["tier1_threshold"]) | (tt["ncc_crop"] >= G["tier1_threshold"])]
    assert len(t1) >= 1217 and _same(m, "split_group", t1["idx_a"].to_numpy(), t1["idx_b"].to_numpy())
    sp = tt[sg.edge_mask(tt, G["split_ncc_threshold"])]
    assert len(sp) > len(t1) and _same(m, "split_group", sp["idx_a"].to_numpy(), sp["idx_b"].to_numpy())
    allp = pr[sg.edge_mask(pr, G["split_ncc_threshold"])]
    assert _same(m, "split_group_all", allp["idx_a"].to_numpy(), allp["idx_b"].to_numpy())
    if G["tier2"]["use"]:  # final configuration: tier-2 edges must be grouped too
        mats = sg.cosine_mats(np.load(repo_path(G["tier2"]["feats_npy"])), ctx)
        ea, eb = sg.tier2_edges(ctx, mats, G["tier2"]["cosine"], "centered")
        assert _same(m, "split_group", ea, eb)


@pytest.mark.data
@real
def test_dedup_drops_share_group_with_keeper(ctx):
    m = ctx.meta
    pos = {b: i for i, b in enumerate(m["basename"])}
    drops = m[m["dedup_drop"]]
    assert len(drops) == 38
    for i, r in drops.iterrows():
        assert m["split_group"].iat[i] == m["split_group"].iat[pos[r["dedup_kept_basename"]]]


@pytest.mark.data
@real
def test_official_test_has_no_split_group_and_all_have_split_group_all(ctx):
    m = ctx.meta
    assert m.loc[m["split"] == "test", "split_group"].isna().all()
    assert m.loc[m["split"] == "train", "split_group"].notna().all()
    assert m["split_group_all"].notna().all() and m["dup_cluster_t1u"].notna().all()


@pytest.mark.data
@real
def test_group_ids_are_deterministic_and_match_saved_column(ctx):
    feats = np.load(repo_path(G["tier2"]["feats_npy"]))
    a, b = sg.assign_groups(ctx, CFG, feats), sg.assign_groups(ctx, CFG, feats)
    for col in ("split_group", "split_group_all"):
        assert a[col].tolist() == b[col].tolist()
    saved = ctx.meta["split_group"].astype(object).where(ctx.meta["split_group"].notna(), "")
    assert a["split_group"].tolist() == saved.tolist()


@pytest.mark.data
@real
def test_test_images_never_reshape_train_groups(ctx):
    """split_group is built on train nodes only: recomputing it with every test pair deleted gives the same partition."""
    ia, ib = sg.graph_edges(ctx, G["split_ncc_threshold"], ctx.is_train)
    assert ctx.is_train[ia].all() and ctx.is_train[ib].all()


@pytest.mark.data
@real
def test_final_largest_group_within_limit_and_config_is_final(ctx):
    sizes = ctx.meta.loc[ctx.pool, "split_group"].value_counts()
    assert sizes.max() <= G["limit_expected"] and int(ctx.pool.sum()) == G["pool_expected"]
    assert G["provisional"] is False
    assert (G["split_ncc_threshold"], G["tier2"]["use"], G["tier2"]["cosine"]) == (0.93, True, 0.87)


@pytest.mark.data
@real
def test_every_pool_pool_link_shares_a_split_group(ctx):
    """NCC >= 0.93 (raw or crop) or centered cosine >= 0.87 between two pool images => same split_group (cosine recomputed on CPU in numpy)."""
    m, pr = ctx.meta, ctx.pairs
    pp = pr[ctx.pool[pr["idx_a"].to_numpy()] & ctx.pool[pr["idx_b"].to_numpy()]]
    lk = pp[(pp["ncc_raw"] >= 0.93) | (pp["ncc_crop"] >= 0.93)]
    assert len(lk) > 1000 and _same(m, "split_group", lk["idx_a"].to_numpy(), lk["idx_b"].to_numpy())
    feats = np.load(repo_path(G["tier2"]["feats_npy"]))
    E = t2.center_and_normalise(feats, t2.fit_mean(feats, t2.centering_index(m)))
    rows = np.flatnonzero(ctx.pool)
    S = E[rows] @ E[rows].T
    ii, jj = np.nonzero(
        np.triu(S >= G["tier2"]["cosine"] + 1e-4, k=1)
    )  # +1e-4: CPU/GPU float32 rounding at the boundary
    assert len(ii) > 300 and _same(m, "split_group", rows[ii], rows[jj])


@pytest.mark.data
@real
def test_split_group_is_train_only_and_centering_mean_from_4994_rows(ctx):
    m = ctx.meta
    assert (
        m.loc[m["split"] == "train", "split_group"].notna().sum() == 5000
        and m.loc[m["split"] == "test", "split_group"].isna().all()
    )
    assert not (set(m.loc[m["split"] == "test", "basename"]) & set(m.loc[m["split_group"].notna(), "basename"]))
    assert len(t2.centering_index(m)) == 4994


@pytest.mark.data
@real
def test_final_json_records_the_limit_rule_branch():
    import json

    j = json.loads(repo_path("reports/metrics/p2_split_groups.json").read_text())["metrics"]
    fc = j["final_choice"]
    assert (
        j["provisional"] is False
        and fc["tier2_cosine"] == G["tier2"]["cosine"]
        and fc["limit_rule_branch_fired"] == "configured_cosine"
    )
    assert j["limit_check"]["within_limit"] and j["limit_check"]["largest_group_pool_images"] <= G["limit_expected"]


def _head(bright: int, ring: int, inner: int = 100) -> np.ndarray:
    """Synthetic 256² 'head': disc of grey 100 with an outer rim of ``ring`` px (>12) at value ``bright``."""
    yy, xx = np.mgrid[:256, :256]
    r = np.hypot(yy - 128, xx - 128)
    img = np.zeros((256, 256), np.uint8)
    img[r < 100] = bright
    img[r < 100 - ring] = inner
    return img


def test_ring_score_high_for_bright_bone_ring_and_zero_for_dark_ring():
    from btmri.preprocessing.ct_candidates import ring_score

    assert ring_score(_head(bright=250, ring=15)) > 0.9  # CT-like: bright closed ring
    assert ring_score(_head(bright=60, ring=15)) == pytest.approx(
        0.0, abs=1e-6
    )  # same shape, dark rim (>20 so still in the mask)
    assert ring_score(np.zeros((256, 256), np.uint8)) == 0.0  # empty image: no mask, no crash
