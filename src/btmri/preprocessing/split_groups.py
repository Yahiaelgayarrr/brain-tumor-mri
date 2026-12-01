"""P2.3 / P2.3b split groups (D-005, D-018 item 1): graph construction, threshold sweeps, tier-2 sweep, final group assignment.

``python -m btmri.preprocessing.split_groups --config configs/splits.yaml``  (after ``ncc_crop`` and ``tier2``)

Vocabulary, in one sentence each:
* *edge*: two images that we declare "the same subject/slice stack" (exact copy, NCC above a threshold, or CNN-feature cosine above a threshold);
* *group*: a connected component of the edge graph (A~B and B~C put A, B, C together), found with union-find / connected components;
* *pool*: the official-train images that can actually enter dev folds (official train minus excluded minus exact-duplicate drops: 4,899 after the A10/A11 CT exclusions, 4,956 before);
* *effective size* of a group: how many pool images (and, for the all-6,000 graph, test images) it holds. Excluded and dropped
  images still take part in the graph as **bridges**, so they cannot hide a link, but they are not counted.

Local choices approved by the Sub-Director (see PHASE_2_LOG): C2 ``split_group`` is built on official-train images only so that
official-test images can never reshape the internal-test; ``split_group_all`` (all 6,000) exists only for clean-t2 and the
official-test cluster bootstrap. C4 a split-grouping pair at threshold t is ``raw NCC >= t`` OR ``cropped NCC >= t``.
Nothing here fits anything on a test image: the only quantities computed from test rows are pair scores (reading is allowed, L1).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from btmri.audit.unionfind import cluster_ids
from btmri.preprocessing import tier2 as t2
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CLASSES = ("gl", "me", "pi", "no")
NEW_COLS = ["split_group", "split_group_all", "dup_cluster_t1u"]
RUN_T2, RUN_SPLIT = (
    "P2-SPL-001",
    "P2-SPL-003",
)  # P2-SPL-002 was the provisional P2.3 grouping; P2.3b (final values) is P2-SPL-003


# ======================================================================================================== inputs
@dataclass
class Ctx:
    """Everything the sweeps need, as flat positional arrays (metadata order, rows 0..5999)."""

    meta: pd.DataFrame
    pairs: (
        pd.DataFrame
    )  # union of raw and cropped pairs >= keep_min: idx_a, idx_b, ncc_raw, ncc_crop, ncc_max, type, class/plane flags
    exact: np.ndarray  # (E, 2) exact (sha256 / pixel-identical) pairs over all 6,000 images
    is_train: np.ndarray
    is_test: np.ndarray
    pool: np.ndarray  # train, not excluded, not dedup-dropped
    cls: np.ndarray  # class_code strings
    plane: np.ndarray
    sortkey: np.ndarray  # train: `index`; test: 5000 + `index` (ordering key for group ids, see ``canonical_ids``)


def build_ctx(cfg: dict) -> Ctx:
    """Load metadata and the raw (P1) + cropped (P2.3) pair tables and merge them into one table keyed by (idx_a, idx_b)."""
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    assert len(meta) == 6000
    proc = repo_path(cfg["paths"]["processed_dir"])
    raw = pd.read_parquet(proc / "dup_pairs_t1.parquet")
    crop = pd.read_parquet(repo_path(cfg["groups"]["pairs_crop_parquet"]))
    for t in (raw, crop):  # both tables must refer to this metadata order
        assert (meta["basename"].to_numpy()[t["idx_a"]] == t["basename_a"].to_numpy()).all()
        assert (meta["basename"].to_numpy()[t["idx_b"]] == t["basename_b"].to_numpy()).all()
    m = (
        raw[["idx_a", "idx_b", "ncc"]]
        .rename(columns={"ncc": "ncc_raw"})
        .merge(crop[["idx_a", "idx_b", "ncc"]].rename(columns={"ncc": "ncc_crop"}), on=["idx_a", "idx_b"], how="outer")
    )
    m["ncc_max"] = m[["ncc_raw", "ncc_crop"]].max(axis=1)  # NaN = below keep_min in that pass, i.e. < 0.90
    sp, cl, pl = (meta[c].to_numpy() for c in ("split", "class_code", "plane_code"))
    a, b = m["idx_a"].to_numpy(), m["idx_b"].to_numpy()
    m["pair_type"] = np.where(sp[a] == sp[b], np.where(sp[a] == "train", "train-train", "test-test"), "train-test")
    m["cross_class"] = cl[a] != cl[b]
    m["cross_plane"] = pl[a] != pl[b]
    ex = raw[raw["sha_equal"] | raw["pixel_equal"]]
    ex = pd.concat([ex, crop[crop["sha_equal"] | crop["pixel_equal"]]])[["idx_a", "idx_b"]].drop_duplicates()
    is_train = sp == "train"
    pool = is_train & ~meta["is_excluded"].to_numpy() & ~meta["dedup_drop"].to_numpy()
    sortkey = np.where(is_train, meta["index"].to_numpy(), 5000 + meta["index"].to_numpy())
    return Ctx(
        meta,
        m.sort_values(["idx_a", "idx_b"]).reset_index(drop=True),
        ex.to_numpy(),
        is_train,
        sp == "test",
        pool,
        cl,
        pl,
        sortkey,
    )


# ======================================================================================================== graph helpers
def components(n: int, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Connected-component label per node 0..n-1 (scipy; same partition as ``btmri.audit.unionfind``, tested)."""
    g = coo_matrix((np.ones(len(ia), dtype=np.int32), (ia, ib)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def canonical_ids(labels: np.ndarray, nodes: np.ndarray, sortkey: np.ndarray, prefix: str = "g") -> np.ndarray:
    """Deterministic group ids: groups of ``nodes`` ordered by their minimum ``sortkey``; id = prefix + 1-based rank, 5 digits.

    The raw component label of scipy depends on traversal order; the rank by minimum `index` does not, so two runs (or two
    machines) produce identical ids. Nodes outside ``nodes`` get "" (the caller turns that into <NA>).
    """
    out = np.full(len(labels), "", dtype=object)
    pos = np.flatnonzero(nodes)
    lab = labels[pos]
    first = pd.Series(sortkey[pos]).groupby(lab).min()  # component -> min key
    rank = first.rank(method="first").astype(int)  # keys are unique inside `nodes` per component
    out[pos] = [f"{prefix}{rank[l]:05d}" for l in lab]
    return out


def edge_mask(pairs: pd.DataFrame, t: float) -> np.ndarray:
    """C4: a split-grouping pair at threshold t is raw NCC >= t OR cropped NCC >= t (NaN compares False)."""
    return ((pairs["ncc_raw"] >= t) | (pairs["ncc_crop"] >= t)).to_numpy()


def graph_edges(
    ctx: Ctx, t: float | None, nodes: np.ndarray, extra: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Edges among ``nodes``: exact pairs ∪ (NCC pairs at ``t``, which at t <= 0.98 contains the tier-1 union) ∪ optional extra edges."""
    ia, ib = [ctx.exact[:, 0]], [ctx.exact[:, 1]]
    if t is not None:
        sel = ctx.pairs[edge_mask(ctx.pairs, t)]
        ia.append(sel["idx_a"].to_numpy())
        ib.append(sel["idx_b"].to_numpy())
    if extra is not None:
        ia.append(extra[0])
        ib.append(extra[1])
    a, b = np.concatenate(ia), np.concatenate(ib)
    keep = nodes[a] & nodes[b]
    return a[keep], b[keep]


def bin_label(lo: int, hi: int | None) -> str:
    return f"{lo}" if hi == lo else (f"{lo}-{hi}" if hi else f">{lo - 1}")


def group_stats(ctx: Ctx, labels: np.ndarray, nodes: np.ndarray, eff: np.ndarray, hist_bins: list, pool_n: int) -> dict:
    """Statistics of one grouping. Size of a group = number of EFFECTIVE nodes (pool images, plus test images for the all-6,000 graph)."""
    lab = labels[nodes]
    size_eff = pd.Series(eff[nodes]).groupby(lab).sum()  # effective members per group
    size_all = pd.Series(np.ones(nodes.sum(), int)).groupby(lab).sum()  # all members (incl. bridges)
    sz_node = size_eff.reindex(lab).to_numpy()
    groups = size_eff[size_eff > 0]
    big = groups.idxmax()
    in_big = (labels == big) & nodes
    pool_in_ns = int((ctx.pool[nodes] & (sz_node >= 2)).sum())
    hist = {}
    for lo, hi in hist_bins:
        sel = (groups >= lo) & ((groups <= hi) if hi else True)
        hist[bin_label(lo, hi)] = {"n_groups": int(sel.sum()), "n_images": int(groups[sel].sum())}
    return {
        "n_groups": int(len(groups)),
        "n_non_singleton_groups": int((groups >= 2).sum()),
        "largest_group_images": int(groups.max()),
        "largest_group_pct_of_pool": 100.0 * int(groups.max()) / pool_n,
        "largest_group_pool_images": int((in_big & ctx.pool).sum()),
        "largest_group_test_images": int((in_big & ctx.is_test).sum()),
        "largest_group_all_members_incl_bridges": int(size_all[big]),
        "size_histogram": hist,
        "pool_images_in_non_singleton_groups": pool_in_ns,
        "pool_pct_in_non_singleton_groups": 100.0 * pool_in_ns / pool_n,
    }


def test_linked_to_train(ctx: Ctx, labels: np.ndarray) -> dict:
    """Official-test images whose group (all-6,000 graph) contains at least one official-train image (any train row, as in P1)."""
    train_groups = set(labels[ctx.is_train].tolist())
    hit = ctx.is_test & np.isin(labels, list(train_groups))
    return {
        "n": int(hit.sum()),
        "denominator": int(ctx.is_test.sum()),
        "pct": 100.0 * hit.sum() / ctx.is_test.sum(),
        "per_class": {
            c: {
                "n": int((hit & (ctx.cls == c)).sum()),
                "denominator": int((ctx.is_test & (ctx.cls == c)).sum()),
                "pct": 100.0 * (hit & (ctx.cls == c)).sum() / max(1, (ctx.is_test & (ctx.cls == c)).sum()),
            }
            for c in CLASSES
        },
    }


# ======================================================================================================== step 2: cropped tier-1
def tier1_block(ctx: Ctx, cfg: dict) -> tuple[dict, np.ndarray]:
    """Cropped tier-1 report at 0.98 + union clusters (raw ∪ cropped ∪ exact, all 6,000 images)."""
    t1 = cfg["groups"]["tier1_threshold"]
    pr = ctx.pairs
    in_raw, in_crop = (pr["ncc_raw"] >= t1).to_numpy(), (pr["ncc_crop"] >= t1).to_numpy()
    kinds = {"raw_only": in_raw & ~in_crop, "crop_only": ~in_raw & in_crop, "both": in_raw & in_crop}
    by_type = lambda m: (
        {k: int((pr["pair_type"][m] == k).sum()) for k in ("train-train", "test-test", "train-test")}
        | {"total": int(m.sum())}
    )  # noqa: E731
    n = len(ctx.meta)
    a, b = pr["idx_a"].to_numpy(), pr["idx_b"].to_numpy()
    # reconstruct the P1 clusters (raw >= t1 plus exact) and compare them with the stored dup_cluster_t1
    sel_raw = in_raw
    ids_raw = cluster_ids(n, list(zip(a[sel_raw], b[sel_raw])) + [tuple(e) for e in ctx.exact])
    same_as_p1 = list(ids_raw) == ctx.meta["dup_cluster_t1"].astype(str).tolist()
    ids_u = cluster_ids(n, list(zip(a[in_raw | in_crop], b[in_raw | in_crop])) + [tuple(e) for e in ctx.exact])
    lab_raw, lab_u = pd.factorize(pd.Series(ids_raw))[0], pd.factorize(pd.Series(ids_u))[0]
    sizes_u = pd.Series(ids_u).value_counts()
    out = {
        "threshold": t1,
        "pairs_ge_threshold": {"raw": by_type(in_raw), "cropped": by_type(in_crop), "union": by_type(in_raw | in_crop)},
        "pairs_by_origin": {k: by_type(v) for k, v in kinds.items()},
        "p1_raw_pairs_match_expected_1210_58_616": bool(
            by_type(in_raw)["train-train"] == 1210
            and by_type(in_raw)["test-test"] == 58
            and by_type(in_raw)["train-test"] == 616
        ),
        "reconstructed_raw_clusters_identical_to_metadata_dup_cluster_t1": bool(same_as_p1),
        "raw_clusters_n_non_singleton": int((pd.Series(ids_raw).value_counts() > 1).sum()),
        "union_clusters": {
            "n_non_singleton": int((sizes_u > 1).sum()),
            "largest_size": int(sizes_u.max()),
            "largest_pct_of_train": 100.0 * int(sizes_u.max()) / int(ctx.is_train.sum()),
            "n_images_in_non_singleton": int(sizes_u[sizes_u > 1].sum()),
        },
        "test_images_with_train_tier1_match": {
            "p1_raw": test_linked_to_train(ctx, lab_raw),
            "union_raw_crop": test_linked_to_train(ctx, lab_u),
            "p1_reference_json_n": 566,
        },
        "n_cropped_pairs_stored_ge_0.90": int(ctx.pairs["ncc_crop"].notna().sum()),
    }
    return out, np.array(ids_u, dtype=object)


# ======================================================================================================== step 3: split-grouping sweep
def random_baseline(ctx: Ctx, n_pairs: int, seed: int) -> dict:
    """Cross-class / cross-plane share of random pool-pool pairs (what a link would look like if it carried no information)."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(ctx.pool)
    i = rng.choice(pool, n_pairs)
    j = rng.choice(pool, n_pairs)
    while (same := i == j).any():  # exactly n_pairs distinct-member pairs
        j[same] = rng.choice(pool, int(same.sum()))
    ix = ctx.meta["index"].to_numpy()
    return {
        "n_pairs": int(len(i)),
        "seed": seed,
        "cross_class_share": float((ctx.cls[i] != ctx.cls[j]).mean()),
        "cross_plane_share": float((ctx.plane[i] != ctx.plane[j]).mean()),
        "adjacent_index_share_le5": float((np.abs(ix[i] - ix[j]) <= 5).mean()),
    }


def band_table(ctx: Ctx, cfg: dict, base: dict) -> list[dict]:
    """Pool-pool pairs per NCC band (max of raw/crop), excluding pairs already >= tier-1 (0.98). Shares are of the pairs in the band."""
    g = cfg["groups"]
    pr = ctx.pairs
    a, b = pr["idx_a"].to_numpy(), pr["idx_b"].to_numpy()
    pp = ctx.pool[a] & ctx.pool[b]
    ix = ctx.meta["index"].to_numpy()
    rows = []
    for lo, hi in g["split_ncc_bands"]:
        m = (
            pp
            & (pr["ncc_max"] >= lo).to_numpy()
            & (pr["ncc_max"] < hi).to_numpy()
            & (pr["ncc_max"] < g["tier1_threshold"]).to_numpy()
        )
        n = int(m.sum())
        both = ((pr["ncc_raw"] >= g["split_ncc_sweep"][0]) & (pr["ncc_crop"] >= g["split_ncc_sweep"][0])).to_numpy()
        src_raw = ((pr["ncc_raw"] >= g["split_ncc_sweep"][0]) & ~(pr["ncc_crop"] >= g["split_ncc_sweep"][0])).to_numpy()
        rows.append(
            {
                "band": [lo, hi],
                "n_pairs": n,
                "cross_class_share": float(pr["cross_class"][m].mean()) if n else None,
                "cross_plane_share": float(pr["cross_plane"][m].mean()) if n else None,
                "adjacent_index_share_le5": float((np.abs(ix[a[m]] - ix[b[m]]) <= 5).mean()) if n else None,
                "n_cross_class": int(pr["cross_class"][m].sum()),
                "n_cross_plane": int(pr["cross_plane"][m].sum()),
                "source_counts": {
                    "both": int((m & both).sum()),
                    "raw_only": int((m & src_raw).sum()),
                    "crop_only": int((m & ~both & ~src_raw).sum()),
                },
                "baseline_cross_class_share": base["cross_class_share"],
                "baseline_cross_plane_share": base["cross_plane_share"],
            }
        )
    return rows


def sweep_ncc(ctx: Ctx, cfg: dict) -> list[dict]:
    """Group statistics for every split-grouping threshold, over (a) official-train only and (b) all 6,000 images."""
    g = cfg["groups"]
    n = len(ctx.meta)
    pool_n = int(ctx.pool.sum())
    rows = []
    for t in g["split_ncc_sweep"]:
        r = {"threshold": t}
        for key, nodes, eff in (
            ("train_only", ctx.is_train, ctx.pool),
            ("all_6000", np.ones(n, bool), ctx.pool | ctx.is_test),
        ):
            ia, ib = graph_edges(ctx, t, nodes)
            lab = components(n, ia, ib)
            r[key] = group_stats(ctx, lab, nodes, eff, g["hist_bins"], pool_n) | {"n_edges": int(len(ia))}
            if key == "all_6000":
                r[key]["test_images_linked_to_train"] = test_linked_to_train(ctx, lab)
        r["largest_group_within_limit_train_only"] = bool(
            r["train_only"]["largest_group_pool_images"] <= g["limit_expected"]
        )
        rows.append(r)
    return rows


# ======================================================================================================== step 4: tier-2
def cosine_mats(feats: np.ndarray, ctx: Ctx) -> dict:
    """Centered and raw cosine over the 5,000 official-train rows (GPU, float32). Mean from official-train non-excluded rows ONLY."""
    rows = t2.centering_index(ctx.meta)
    mean = t2.fit_mean(feats, rows)
    tr = np.flatnonzero(ctx.is_train)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"centering_rows": rows, "mean_norm": float(np.linalg.norm(mean)), "train_pos": tr}
    for name, mu in (("centered", mean), ("raw", None)):
        e = torch.from_numpy(t2.center_and_normalise(feats, mu)[tr]).to(dev)
        out[name] = (e @ e.T).float()
    return out


def tier2_edges(ctx: Ctx, mats: dict, c: float, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Train-train tier-2 edges (cosine >= c) as positional metadata indices, upper triangle only."""
    tr = mats["train_pos"]
    G = mats[mode]
    ii, jj = torch.nonzero(torch.triu(G >= c, diagonal=1), as_tuple=True)
    return tr[ii.cpu().numpy()], tr[jj.cpu().numpy()]


def sweep_tier2(ctx: Ctx, cfg: dict, mats: dict, base: dict) -> dict:
    """Cosine sweep: pair counts, pairs added beyond the NCC >= 0.93 links, their cross-class/plane share, and group sizes."""
    g = cfg["groups"]
    n, pool_n = len(ctx.meta), int(ctx.pool.sum())
    tr = mats["train_pos"]
    dev = mats["centered"].device
    pool_tr = torch.from_numpy(ctx.pool[tr]).to(dev)
    pp = torch.triu(pool_tr[:, None] & pool_tr[None, :], diagonal=1)
    pos = {int(p): k for k, p in enumerate(tr)}
    lo = g["split_ncc_sweep"][0]
    pr = ctx.pairs[ctx.pairs["pair_type"] == "train-train"]
    pr = pr[(pr["ncc_max"] >= lo)]
    L = torch.zeros(len(tr), len(tr), dtype=torch.bool, device=dev)
    li = torch.tensor([pos[int(x)] for x in pr["idx_a"]], device=dev)
    lj = torch.tensor([pos[int(x)] for x in pr["idx_b"]], device=dev)
    L[li, lj] = True
    L[lj, li] = True
    cc = torch.from_numpy(ctx.cls[tr][:, None] != ctx.cls[tr][None, :]).to(dev)
    cp = torch.from_numpy(ctx.plane[tr][:, None] != ctx.plane[tr][None, :]).to(dev)
    prov = g["split_ncc_threshold"]
    ia0, ib0 = graph_edges(ctx, prov, ctx.is_train)
    out = {
        "ncc_links_reference": f"pool-pool pairs with max(raw, crop) NCC >= {lo}",
        "n_ncc_links_pool_pool": int((L & pp).sum().item()),
        "split_ncc_threshold": prov,
        "rows": {},
    }
    for mode in ("centered", "raw"):
        rows = []
        for c in g["tier2"]["cosine_sweep"]:
            sel = (mats[mode] >= c) & pp
            add = sel & ~L
            n_sel, n_add = int(sel.sum().item()), int(add.sum().item())
            ea, eb = tier2_edges(ctx, mats, c, mode)
            lab_alone = components(n, ea, eb)
            lab_comb = components(n, np.concatenate([ea, ia0]), np.concatenate([eb, ib0]))
            row = {
                "cosine": c,
                "n_pairs_pool_pool": n_sel,
                "n_pairs_added_beyond_ncc_0.93": n_add,
                "n_edges_train_graph": int(len(ea)),
                "added_cross_class_share": float((add & cc).sum().item() / n_add) if n_add else None,
                "added_cross_plane_share": float((add & cp).sum().item() / n_add) if n_add else None,
                "tier2_alone": group_stats(ctx, lab_alone, ctx.is_train, ctx.pool, g["hist_bins"], pool_n),
                "combined_with_ncc": group_stats(ctx, lab_comb, ctx.is_train, ctx.pool, g["hist_bins"], pool_n),
            }
            row["combined_within_limit"] = bool(
                row["combined_with_ncc"]["largest_group_pool_images"] <= g["limit_expected"]
            )
            rows.append(row)
            print(
                f"  tier-2 {mode:8s} c={c:.2f}  pairs {n_sel:>9d} added {n_add:>9d}  largest alone {row['tier2_alone']['largest_group_pool_images']:>5d}  "
                f"combined {row['combined_with_ncc']['largest_group_pool_images']:>5d}",
                flush=True,
            )
        ok = [r["cosine"] for r in rows if r["combined_within_limit"]]
        out["rows"][mode] = rows
        out[f"lowest_cosine_combined_within_limit_{mode}"] = min(ok) if ok else None
    out["baseline_random_pairs"] = base
    return out


# ======================================================================================================== step 5: assignment
def tier2_edges_all(ctx: Ctx, feats: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Tier-2 edges (centered cosine >= c) over ALL 6,000 images, positional indices, upper triangle (P2.3c, D-007 clean-t2).

    The centering mean is still fitted on the 4,994 official-train non-excluded rows only; test rows are merely embedded with it
    and compared (scores), nothing is fitted on them (L1).
    """
    mean = t2.fit_mean(feats, t2.centering_index(ctx.meta))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e = torch.from_numpy(t2.center_and_normalise(feats, mean)).to(dev)
    ii, jj = torch.nonzero(torch.triu((e @ e.T) >= c, diagonal=1), as_tuple=True)
    return ii.cpu().numpy(), jj.cpu().numpy()


def assign_groups(
    ctx: Ctx,
    cfg: dict,
    feats: np.ndarray | None = None,
    tier2_cosine: float | None | str = "cfg",
    all_tier2: bool = True,
) -> dict[str, np.ndarray]:
    """split_group (official-train only), split_group_all (all 6,000), by the configured edges.

    Edges = exact ∪ raw NCC >= t ∪ cropped NCC >= t ∪ (train-train tier-2 centered cosine >= c, when tier-2 is on). ``tier2_cosine``
    overrides the configured cosine (``None`` = tier-2 off) so the P2.3b limit rule can try the fallbacks with the same code that
    writes the final column. Excluded and dropped train images are bridges (C2). ``split_group`` (official-train only) gets the
    train-train tier-2 edges, so a test image can never reshape the dev folds. Since P2.3c ``split_group_all`` also gets tier-2
    edges over all 6,000 images (``all_tier2=True``; D-007: clean-t2 = no tier-2 neighbour in train); ``all_tier2=False``
    reproduces the P2.3b NCC-only version for the before/after comparison.
    """
    g = cfg["groups"]
    n = len(ctx.meta)
    c = (g["tier2"]["cosine"] if g["tier2"]["use"] else None) if tier2_cosine == "cfg" else tier2_cosine
    extra = None
    if c is not None:
        if feats is None:
            feats = np.load(repo_path(g["tier2"]["feats_npy"]))
        extra = tier2_edges(ctx, cosine_mats(feats, ctx), c, "centered")
        extra_all = tier2_edges_all(ctx, feats, c) if all_tier2 else None
    else:
        extra_all = None
    out = {}
    for col, nodes in (("split_group", ctx.is_train), ("split_group_all", np.ones(n, bool))):
        ia, ib = graph_edges(ctx, g["split_ncc_threshold"], nodes, extra if col == "split_group" else extra_all)
        out[col] = canonical_ids(components(n, ia, ib), nodes, ctx.sortkey)
    return out


def pool_group_sizes(ctx: Ctx, ids: np.ndarray) -> pd.Series:
    """Effective size (pool images) of every train group id; excluded/dropped images are bridges and not counted."""
    return pd.Series(ids[ctx.pool]).value_counts()


def apply_limit_rule(ctx: Ctx, cfg: dict, feats: np.ndarray, limit: int) -> dict:
    """P2.3b deterministic limit rule; returns the winning branch and the trace of every attempt.

    1. configured tier-2 cosine; 2. if the train-only largest pool group > ``limit``, retry ``limit_rule.retry_cosines`` in order;
    3. if still above, tier-2 off at the configured NCC; 4. if still above -> ``branch = "STOP"`` (the caller raises: QUESTION).
    A fallback is a decision about the final values, so it must be written back to the config by hand; main() refuses to continue
    when the winning cosine differs from the config.
    """
    g = cfg["groups"]
    mats = cosine_mats(feats, ctx)
    cand = [("configured_cosine", g["tier2"]["cosine"])] if g["tier2"]["use"] else []
    cand += [
        (f"retry_cosine_{c}", c)
        for c in g["limit_rule"]["retry_cosines"]
        if not g["tier2"]["use"] or c > g["tier2"]["cosine"]
    ]
    cand += [("tier2_off", None)]
    trace = []
    for name, c in cand:
        extra = tier2_edges(ctx, mats, c, "centered") if c is not None else None
        ia, ib = graph_edges(ctx, g["split_ncc_threshold"], ctx.is_train, extra)
        ids = canonical_ids(components(len(ctx.meta), ia, ib), ctx.is_train, ctx.sortkey)
        big = int(pool_group_sizes(ctx, ids).max())
        trace.append(
            {"branch": name, "tier2_cosine": c, "largest_group_pool_images": big, "within_limit": bool(big <= limit)}
        )
        print(f"  limit rule: {name:20s} cosine {c}  largest train-only pool group {big} (limit {limit})", flush=True)
        if big <= limit:
            return {"branch": name, "tier2_use": c is not None, "tier2_cosine": c, "trace": trace}
    return {"branch": "STOP", "tier2_use": False, "tier2_cosine": None, "trace": trace}


def largest_groups(ctx: Ctx, col: pd.Series, k: int = 5) -> list[dict]:
    """The k largest groups by pool size: size, class and plane composition, and the number of excluded/dropped bridges inside."""
    meta = ctx.meta
    sizes = col[ctx.pool].value_counts()
    rows = []
    for gid, size in sizes.head(k).items():
        members = (col == gid).fillna(False).to_numpy(dtype=bool)
        pool_m = members & ctx.pool
        rows.append(
            {
                "split_group": gid,
                "pool_images": int(size),
                "members_incl_bridges": int(members.sum()),
                "classes": {c: int((pool_m & (ctx.cls == c)).sum()) for c in CLASSES},
                "planes": {pl: int((pool_m & (ctx.plane == pl)).sum()) for pl in ("ax", "co", "sa")},
                "min_file_index": int(meta["index"].to_numpy()[pool_m].min()),
                "max_file_index": int(meta["index"].to_numpy()[pool_m].max()),
                "n_distinct_classes": int(sum(1 for c in CLASSES if (pool_m & (ctx.cls == c)).any())),
            }
        )
    return rows


def write_columns(meta_path, ids: dict[str, np.ndarray], t1u: np.ndarray) -> pd.DataFrame:
    """Add the three columns at the END of metadata.parquet (idempotent: drop and re-add; official-test split_group = <NA>)."""
    meta = pd.read_parquet(meta_path)
    meta = meta[[c for c in meta.columns if c not in NEW_COLS]]
    for col in ("split_group", "split_group_all"):
        meta[col] = pd.array([v if v != "" else pd.NA for v in ids[col]], dtype="string")
    meta["dup_cluster_t1u"] = pd.array(t1u, dtype="string")
    meta.to_parquet(meta_path, index=False)
    return pd.read_parquet(meta_path)


# ======================================================================================================== main
def main() -> None:
    from btmri.preprocessing import split_groups_figures as figs

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    g = cfg["groups"]
    t0 = time.time()
    ctx = build_ctx(cfg)
    n_pool = int(ctx.pool.sum())
    meta_ex = ctx.meta["is_excluded"].to_numpy().astype(bool)
    assert n_pool == g["pool_expected"], (n_pool, g["pool_expected"])
    limit = int(np.floor(g["max_group_frac"] * n_pool))
    assert limit == g["limit_expected"]
    feats = np.load(repo_path(g["tier2"]["feats_npy"]))
    assert feats.shape[0] == 6000
    base = random_baseline(ctx, g["baseline_pairs"], int(cfg["seed"]))
    t1_block, t1u = tier1_block(ctx, cfg)
    print(
        "tier-1:",
        json.dumps(t1_block["pairs_by_origin"]),
        "| P1 raw pairs match:",
        t1_block["p1_raw_pairs_match_expected_1210_58_616"],
    )
    sweep = sweep_ncc(ctx, cfg)
    for r in sweep:
        print(
            f"  NCC {r['threshold']}: largest train-only {r['train_only']['largest_group_pool_images']} (all-6000 {r['all_6000']['largest_group_images']}), "
            f"non-singleton {r['train_only']['pool_pct_in_non_singleton_groups']:.2f}%"
        )
    bands = band_table(ctx, cfg, base)
    mats = cosine_mats(feats, ctx)
    sweep_t2 = sweep_tier2(ctx, cfg, mats, base)
    review = figs.sample_pairs(ctx, cfg, mats, seed=int(cfg["seed"]))

    # ---- P2.3b limit rule (deterministic) and the final assignment
    rule = apply_limit_rule(ctx, cfg, feats, limit)
    if rule["branch"] == "STOP":
        raise SystemExit(
            f"STOP -> QUESTION: train-only largest group > {limit} even with tier-2 off at NCC {g['split_ncc_threshold']}: {rule['trace']}"
        )
    cfg_c = g["tier2"]["cosine"] if g["tier2"]["use"] else None
    if rule["tier2_cosine"] != cfg_c:
        raise SystemExit(
            f"limit rule fired '{rule['branch']}' (cosine {rule['tier2_cosine']}) but configs/splits.yaml says {cfg_c}: "
            f"update tier2.use/cosine in the config (a decision to report) and re-run. trace={rule['trace']}"
        )
    ids = assign_groups(ctx, cfg, feats, tier2_cosine=rule["tier2_cosine"])
    meta = write_columns(repo_path(cfg["paths"]["metadata_parquet"]), ids, t1u)
    ctx.meta = meta

    # ---- final group statistics (from the column just written, so the JSON describes the saved data)
    sg, sga = meta["split_group"], meta["split_group_all"]
    n = len(meta)
    lab_tr = pd.factorize(sg.fillna("~"))[0]
    fin_tr = group_stats(ctx, lab_tr, ctx.is_train, ctx.pool, g["hist_bins"], n_pool)
    lab_all = pd.factorize(sga)[0]
    fin_all = group_stats(ctx, lab_all, np.ones(n, bool), ctx.pool | ctx.is_test, g["hist_bins"], n_pool)
    fin_all["test_images_linked_to_train"] = test_linked_to_train(ctx, lab_all)
    top = largest_groups(ctx, sg)
    sizes = sg.dropna().value_counts()
    ncc_only_ids = assign_groups(ctx, cfg, feats, tier2_cosine=None)["split_group"]
    nc = pd.DataFrame({"g": sg[ctx.pool].to_numpy(), "c": ctx.cls[ctx.pool]}).groupby("g")["c"].nunique()
    mixed = {
        "n_groups_with_more_than_one_class": int((nc > 1).sum()),
        "pool_images_in_them": int(sg[ctx.pool].isin(nc[nc > 1].index).sum()),
        "note": "classes mix only through cross-class NCC links (<= 2.1% of linked pairs, see bands); tier-2-added pairs are 0% cross-class",
        "n_mixed_groups_ncc_only": int(
            (pd.DataFrame({"g": ncc_only_ids[ctx.pool], "c": ctx.cls[ctx.pool]}).groupby("g")["c"].nunique() > 1).sum()
        ),
    }
    ncc_only = assign_groups(ctx, cfg, feats, tier2_cosine=None)[
        "split_group"
    ]  # same NCC edges, tier-2 off: what tier-2 adds
    ncc_only_stats = group_stats(
        ctx, pd.factorize(pd.Series(ncc_only).replace("", "~"))[0], ctx.is_train, ctx.pool, g["hist_bins"], n_pool
    )
    row_t2 = (
        next(r for r in sweep_t2["rows"]["centered"] if abs(r["cosine"] - rule["tier2_cosine"]) < 1e-9)
        if rule["tier2_use"]
        else None
    )
    checks = {
        "largest_group_pool_images": fin_tr["largest_group_pool_images"],
        "limit": limit,
        "within_limit": bool(fin_tr["largest_group_pool_images"] <= limit),
        "sweep_monotone_train_only": all(
            sweep[i]["train_only"]["largest_group_images"] >= sweep[i + 1]["train_only"]["largest_group_images"]
            for i in range(len(sweep) - 1)
        ),
        "sweep_monotone_all_6000": all(
            sweep[i]["all_6000"]["largest_group_images"] >= sweep[i + 1]["all_6000"]["largest_group_images"]
            for i in range(len(sweep) - 1)
        ),
        "p1_raw_pairs_1210_58_616": t1_block["p1_raw_pairs_match_expected_1210_58_616"],
        "official_test_split_group_null": bool(sg[ctx.is_test].isna().all()),
        "official_train_split_group_non_null": bool(sg[ctx.is_train].notna().all()),
        "n_official_train_rows": int(ctx.is_train.sum()),
        "split_group_all_non_null": bool(sga.notna().all()),
        "train_only_graph_has_no_test_node": bool(
            ctx.is_train[graph_edges(ctx, g["split_ncc_threshold"], ctx.is_train)[0]].all()
        ),
        "centering_rows": int(len(mats["centering_rows"])),
        "centering_rows_are_official_train_non_excluded": bool(
            (meta["split"].to_numpy()[mats["centering_rows"]] == "train").all()
            and not (meta["exclusion_reason"] == "label_conflict").to_numpy()[mats["centering_rows"]].any()
        ),
        "n_train_split_groups_incl_excluded_and_dropped": int(sizes.size),
        "provisional": bool(g["provisional"]),
    }
    assert (
        checks["official_test_split_group_null"]
        and checks["official_train_split_group_non_null"]
        and checks["train_only_graph_has_no_test_node"]
    )
    assert (
        checks["centering_rows"] == 4994
        and checks["centering_rows_are_official_train_non_excluded"]
        and checks["within_limit"]
    )
    final_choice = {
        "split_ncc_threshold": g["split_ncc_threshold"],
        "tier2_included": bool(rule["tier2_use"]),
        "tier2_cosine": rule["tier2_cosine"],
        "tier2_centering": g["tier2"]["centering"],
        "tier2_centering_rows": int(len(mats["centering_rows"])),
        "limit_rule_branch_fired": rule["branch"],
        "limit_rule_trace": rule["trace"],
        "n_tier2_edges_train_train": int(len(tier2_edges(ctx, mats, rule["tier2_cosine"], "centered")[0]))
        if rule["tier2_use"]
        else 0,
        "n_tier2_pairs_added_pool_pool_beyond_ncc_0.93": row_t2["n_pairs_added_beyond_ncc_0.93"] if row_t2 else 0,
        "added_cross_class_share": row_t2["added_cross_class_share"] if row_t2 else None,
        "added_cross_plane_share": row_t2["added_cross_plane_share"] if row_t2 else None,
        "largest_group_ncc_only_pool_images": ncc_only_stats["largest_group_pool_images"],
        "largest_group_final_pool_images": fin_tr["largest_group_pool_images"],
        "decision_evidence": g["decision_evidence"],
    }
    arts = [
        "data/processed/dup_pairs_crop.parquet",
        g["tier2"]["feats_npy"],
        g["tier2"]["names_txt"],
        str(repo_path(g["tier2"]["feats_npy"]).with_suffix(".info.json").relative_to(repo_path("."))),
        "data/processed/metadata.parquet",
        "reports/figures/p2_split_threshold_sweep.png",
        "reports/figures/p2_split_pairs_review.png",
        "reports/figures/p2_tier2_sweep.png",
        "reports/figures/p2_tier2_pairs_review.png",
    ]
    info = json.loads(
        repo_path(g["tier2"]["feats_npy"]).with_suffix(".info.json").read_text()
    )  # written by tier2.run (weight tag, versions)
    m_t2 = {
        "backbone": info,
        "input": {
            "size": g["tier2"]["input_size"],
            "channels": "grayscale replicated to 3",
            "normalisation": "ImageNet mean/std",
            "precision": "float32, TF32 off, eval mode, no grad",
        },
        "centering": {
            "mode": g["tier2"]["centering"],
            "n_rows": int(len(mats["centering_rows"])),
            "rows": "official-train images not excluded by the ORIGINAL P2.1 list (frozen 4,994: includes the 38 exact duplicates and the 59 CT images excluded later by A10/A11; excludes test, the 4 label-conflict and the 2 c00260 train images)",
            "mean_vector_l2_norm": mats["mean_norm"],
            "applied_to": "all 6,000 images, then L2-normalised",
        },
        "sweep": sweep_t2,
        "cropped_tier1": t1_block,
        "review_pairs": {"seed": review["seed"], "bands": review["tier2_band_sizes"], "pairs": review["tier2"]},
        "final_choice": final_choice,
        "pool": {"n": n_pool, "limit_2pct": limit},
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_duplicates_tier2.json",
        run_id=RUN_T2,
        phase=2,
        task="SPL",
        cfg=cfg,
        split="official_train_pool+all_6000",
        artifacts=arts,
        metrics=m_t2,
    )
    m_sp = {
        "provisional": False,
        "final_set_by": "P2.3b (run P2-SPL-003); supersedes the provisional P2-SPL-002 values (NCC 0.95, tier-2 off)",
        "pool": {
            "n": n_pool,
            "limit_2pct": limit,
            "n_excluded_train": int((ctx.is_train & meta_ex).sum()),
            "n_dedup_dropped": int((ctx.is_train & ctx.meta["dedup_drop"].to_numpy()).sum()),
            "definition": "official train - excluded (D-019 + A10/A11 CT) - exact duplicates dropped",
        },
        "ncc_sweep": sweep,
        "bands": bands,
        "baseline_random_pairs": base,
        "review_pairs": {"seed": review["seed"], "pairs": review["split"]},
        "final_choice": final_choice,
        "edges": "exact ∪ (raw NCC >= t) ∪ (cropped NCC >= t) ∪ (centered tier-2 cosine >= c, train-train, split_group only); t <= 0.98 contains the tier-1 union",
        "final_group_stats": {
            "split_group_official_train": {
                "threshold": g["split_ncc_threshold"],
                "tier2_cosine": rule["tier2_cosine"],
                **fin_tr,
            },
            "split_group_all_6000": {
                "threshold": g["split_ncc_threshold"],
                "tier2_cosine": rule["tier2_cosine"],
                "tier2": "centered cosine edges over all 6,000 images (P2.3c)",
                **fin_all,
            },
            "split_group_official_train_ncc_only_for_comparison": {
                "threshold": g["split_ncc_threshold"],
                "tier2_cosine": None,
                **ncc_only_stats,
            },
        },
        "largest_group": top[0],
        "five_largest_groups": top,
        "mixed_class_groups": mixed,
        "limit_check": checks,
        "definitions": {
            "group_size": "effective members: pool images (+ official-test images for the all-6000 graph); excluded and dropped "
            "train images are bridges only",
            "ids": "g + 1-based rank of the group by its minimum sortkey (train: `index`; test: 5000 + `index`)",
        },
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_split_groups.json",
        run_id=RUN_SPLIT,
        phase=2,
        task="SPL",
        cfg=cfg,
        split="official_train_pool+all_6000",
        artifacts=arts,
        metrics=m_sp,
    )
    figs.make_all(ctx, cfg, review, sweep, bands, base, sweep_t2, final_choice)
    print(
        f"done in {time.time() - t0:.0f}s | final largest group {fin_tr['largest_group_pool_images']} (limit {limit}) | branch {rule['branch']} | checks {checks}"
    )


if __name__ == "__main__":
    main()
