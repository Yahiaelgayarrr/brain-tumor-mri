"""P1.3 duplicate audit driver: exact duplicates, NCC near-duplicates, sweep, candidate clusters.
``python -m btmri.audit.duplicates --config configs/audit.yaml``

Outputs (see Brief item 5, D-005): reports/metrics/p1_duplicates_exact.json (P1-AUD-005),
reports/metrics/p1_duplicates_near.json (P1-AUD-006), data/processed/{dup_pairs_t1,dup_nn_t1,
dup_clusters_t1_candidates}.parquet and dup_gray64_t1.npy (the 64x64 images the figures reuse).

Why: duplicates that straddle train and test inflate scores; duplicates that straddle folds inflate validation.
Only the 6,000 classification images are used (the segmentation copies are a mapping, D-005). The threshold is
NOT chosen here: 0.98 is provisional until the Sub-Director's visual review (P1.3b). Reading test images is
allowed (L1: nothing is fitted); nothing here influences training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from btmri.audit.ncc import TRANSFORMS, all_pairs, normalise, pair_scores, setup_gpu, to_small
from btmri.audit.unionfind import cluster_ids, cluster_sizes
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

PAIR_TYPES = ("train-train", "test-test", "train-test")


def _load(args: tuple[str, int]) -> tuple[np.ndarray, str]:
    """Decode one image: (64x64 uint8 small image, sha256 of the decoded grayscale pixels + shape)."""
    path, size = args
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"))
    return to_small(gray, size), hashlib.sha256(gray.tobytes() + str(gray.shape).encode()).hexdigest()


def pair_type(sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    """'train-train' | 'test-test' | 'train-test' (order-free) from two split arrays."""
    out = np.where(sa == sb, np.where(sa == "train", "train-train", "test-test"), "train-test")
    return out.astype(object)


def exact_groups(keys: pd.Series) -> list[list[int]]:
    """Index groups (size >= 2) of identical keys, members ascending, groups ordered by first member."""
    g = keys.groupby(keys).indices
    return sorted([sorted(v.tolist()) for v in g.values() if len(v) >= 2], key=lambda x: x[0])


def exact_report(meta: pd.DataFrame, groups: list[list[int]], cap: int = 50) -> dict:
    """Group/pair counts per pair type, cross-class and cross-plane groups, test images with a train twin."""
    pairs = {t: 0 for t in PAIR_TYPES}
    twin_test = set()
    for g in groups:
        sp = meta["split"].to_numpy()[g]
        a, b = int((sp == "train").sum()), int((sp == "test").sum())
        pairs["train-train"] += a * (a - 1) // 2
        pairs["test-test"] += b * (b - 1) // 2
        pairs["train-test"] += a * b
        if a and b:
            twin_test.update(i for i, s in zip(g, sp) if s == "test")
    n_test = int((meta["split"] == "test").sum())
    cc = [
        g
        for g in groups
        if meta["class_code"].to_numpy()[g].tolist().__len__() and len(set(meta["class_code"].to_numpy()[g])) > 1
    ]
    cp = [g for g in groups if len(set(meta["plane_code"].to_numpy()[g])) > 1]
    describe = lambda g: [
        {
            "basename": meta["basename"].iat[i],
            "split": meta["split"].iat[i],
            "class": meta["class_code"].iat[i],  # noqa: E731
            "plane": meta["plane_code"].iat[i],
        }
        for i in g
    ]
    sizes = pd.Series([len(g) for g in groups]).value_counts().sort_index()
    return {
        "n_groups": len(groups),
        "n_images_in_groups": int(sum(map(len, groups))),
        "n_redundant_copies": int(sum(len(g) - 1 for g in groups)),
        "group_size_distribution": {int(k): int(v) for k, v in sizes.items()},
        "pairs": {**pairs, "total": sum(pairs.values())},
        "images_in_groups_by_split": {
            s: int(sum((meta["split"].to_numpy()[g] == s).sum() for g in groups)) for s in ("train", "test")
        },
        "test_images_with_train_twin": {
            "n": len(twin_test),
            "denominator": n_test,
            "pct": 100 * len(twin_test) / n_test,
        },
        "n_cross_class_groups": len(cc),
        "cross_class_groups": [describe(g) for g in cc[:cap]],
        "n_cross_plane_groups": len(cp),
        "cross_plane_groups": [describe(g) for g in cp[:cap]],
        "example_groups": [describe(g) for g in groups[:10]],
    }


def pct(n: int, d: int) -> dict:
    """{n, denominator, pct}: percentages are always recomputed from counts."""
    return {"n": int(n), "denominator": int(d), "pct": 100.0 * n / d if d else None}


def name(t: float) -> str:
    """0.97 -> '097', 0.985 -> '0985' (column suffix)."""
    return f"{t:.3f}".rstrip("0").replace("0.", "0", 1).replace(".", "")


def edges_at(pairs: pd.DataFrame, t: float, exact_edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Edges for clustering at threshold t: NCC pairs >= t plus all exact (sha / pixel) pairs."""
    sub = pairs[pairs["ncc"] >= t]
    return list(zip(sub["idx_a"], sub["idx_b"])) + exact_edges


def cluster_stats(meta: pd.DataFrame, ids: list[str]) -> dict:
    """Non-singleton cluster statistics: counts, % of train/test images inside, spanning clusters, largest cluster."""
    ser = pd.Series(ids)
    sizes = cluster_sizes(ids)
    ns = {c for c, s in sizes.items() if s > 1}
    in_ns = ser.isin(ns).to_numpy()
    sp = meta["split"].to_numpy()
    span = 0
    for c in ns:
        s = set(sp[(ser == c).to_numpy()])
        span += s == {"train", "test"}
    big = max(sizes.values())
    big_id = max(sizes, key=sizes.get)
    members = sp[(ser == big_id).to_numpy()]
    n_train, n_test = int((sp == "train").sum()), int((sp == "test").sum())
    return {
        "n_non_singleton_clusters": len(ns),
        "train_images_in_non_singleton": pct(int((in_ns & (sp == "train")).sum()), n_train),
        "test_images_in_non_singleton": pct(int((in_ns & (sp == "test")).sum()), n_test),
        "n_clusters_spanning_train_test": int(span),
        "largest_cluster_size": int(big),
        "largest_cluster_pct_of_train": 100.0 * big / n_train,
        "largest_cluster_train_members": int((members == "train").sum()),
        "largest_cluster_test_members": int((members == "test").sum()),
        "cluster_size_distribution": {
            int(k): int(v) for k, v in pd.Series(list(sizes.values())).value_counts().sort_index().items()
        },
    }


def sweep_row(
    meta: pd.DataFrame, pairs: pd.DataFrame, nn: pd.DataFrame, t: float, exact_edges: list, provisional: float
) -> dict:
    """All sweep quantities at one threshold (pair counts per type, cross-class/plane, % with match, clusters)."""
    sub = pairs[pairs["ncc"] >= t]
    by = lambda df: {**{k: int((df["pair_type"] == k).sum()) for k in PAIR_TYPES}, "total": len(df)}  # noqa: E731
    n_test, n_train = int((meta["split"] == "test").sum()), int((meta["split"] == "train").sum())
    ids = cluster_ids(len(meta), edges_at(pairs, t, exact_edges))
    return {
        "threshold": t,
        "provisional": bool(abs(t - provisional) < 1e-9),
        "pairs": by(sub),
        "cross_class_pairs": by(sub[sub["cross_class"]]),
        "cross_plane_pairs": by(sub[sub["cross_plane"]]),
        "test_with_train_match": pct(int(((nn["split"] == "test") & (nn["nn_ncc_train"] >= t)).sum()), n_test),
        "train_with_other_train_match": pct(int(((nn["split"] == "train") & (nn["nn_ncc_train"] >= t)).sum()), n_train),
        "clusters": cluster_stats(meta, ids),
    }


def group_stats(ids: list[str], is_train: np.ndarray) -> dict:
    """Group statistics for one graph: largest group, % of train in non-singleton groups, group counts."""
    ser = pd.Series(ids)
    sizes = ser.value_counts()
    ns = set(sizes.index[sizes > 1])
    in_ns = ser.isin(ns).to_numpy()
    n_train = int(is_train.sum())
    big_id = sizes.index[0]
    members = (ser == big_id).to_numpy()
    return {
        "largest_group_size": int(sizes.iloc[0]),
        "largest_group_pct_of_train": 100.0 * int(sizes.iloc[0]) / n_train,
        "largest_group_train_members": int((members & is_train).sum()),
        "largest_group_test_members": int((members & ~is_train).sum()),
        "train_in_non_singleton_groups": pct(int((in_ns & is_train).sum()), n_train),
        "n_non_singleton_groups": len(ns),
        "n_groups_gt_10_images": int((sizes > 10).sum()),
    }


def split_grouping_inputs(meta: pd.DataFrame, pairs: pd.DataFrame, thresholds: list[float], max_pct: float) -> dict:
    """D-018 item 1 inputs: union-find at several NCC thresholds, always including exact pairs, over (a) all 6,000 images and
    (b) official-train images only (train-train edges). Flags thresholds whose largest group exceeds ``max_pct`` of train."""
    N = len(meta)
    is_train = (meta["split"] == "train").to_numpy()
    exact = pairs[pairs["sha_equal"] | pairs["pixel_equal"]]
    ex_all = list(zip(exact["idx_a"], exact["idx_b"]))
    ex_tr = list(
        zip(
            exact.loc[exact["pair_type"] == "train-train", "idx_a"],
            exact.loc[exact["pair_type"] == "train-train", "idx_b"],
        )
    )
    out = {
        "rule": "union-find over pairs with NCC >= threshold plus exact (sha256 / pixel-identical) pairs; (a) all images, (b) train-train edges only",
        "n_train": int(is_train.sum()),
        "max_largest_group_pct_of_train": max_pct,
        "thresholds": [],
    }
    for t in thresholds:
        sub = pairs[pairs["ncc"] >= t]
        tr = sub[sub["pair_type"] == "train-train"]
        a = group_stats(cluster_ids(N, list(zip(sub["idx_a"], sub["idx_b"])) + ex_all), is_train)
        b = group_stats(cluster_ids(N, list(zip(tr["idx_a"], tr["idx_b"])) + ex_tr), is_train)
        # (b) is computed over all N nodes but only train-train edges exist, so test nodes stay singletons: restrict the stats to train nodes
        ids_b = cluster_ids(N, list(zip(tr["idx_a"], tr["idx_b"])) + ex_tr)
        ser = pd.Series(ids_b)[is_train]
        sz = ser.value_counts()
        b = {
            "largest_group_size": int(sz.iloc[0]),
            "largest_group_pct_of_train": 100.0 * int(sz.iloc[0]) / int(is_train.sum()),
            "train_in_non_singleton_groups": pct(int(ser.isin(set(sz.index[sz > 1])).sum()), int(is_train.sum())),
            "n_non_singleton_groups": int((sz > 1).sum()),
            "n_groups_gt_10_images": int((sz > 10).sum()),
        }
        out["thresholds"].append(
            {
                "threshold": t,
                "all_images": a,
                "train_only": b,
                "exceeds_max_pct_all_images": a["largest_group_pct_of_train"] > max_pct,
                "exceeds_max_pct_train_only": b["largest_group_pct_of_train"] > max_pct,
            }
        )
    out["any_threshold_exceeds_max"] = any(
        r["exceeds_max_pct_all_images"] or r["exceeds_max_pct_train_only"] for r in out["thresholds"]
    )
    return out


def add_split_grouping_only(cfg: dict) -> None:
    """Add ``split_grouping_inputs`` to the existing near-duplicate JSON without touching any other key (no GPU re-run)."""
    d = cfg["duplicates"]
    path = repo_path(cfg["paths"]["metrics_dir"]) / "p1_duplicates_near.json"
    old = json.loads(path.read_text())["metrics"]
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    pairs = pd.read_parquet(repo_path(cfg["paths"]["processed_dir"]) / "dup_pairs_t1.parquet")
    new = {
        **old,
        "split_grouping_inputs": split_grouping_inputs(
            meta, pairs, d["split_grouping_thresholds"], d["split_group_max_pct_train"]
        ),
    }
    write_metrics_json(
        path,
        run_id="P1-AUD-006",
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=new,
        artifacts=[
            "data/processed/dup_pairs_t1.parquet",
            "data/processed/dup_nn_t1.parquet",
            "data/processed/dup_clusters_t1_candidates.parquet",
            "data/processed/dup_gray64_t1.npy",
        ],
    )
    after = json.loads(path.read_text())["metrics"]
    same = all(json.dumps(after[k], sort_keys=True) == json.dumps(old[k], sort_keys=True) for k in old)
    print(f"existing keys byte-identical after adding split_grouping_inputs: {same} ({len(old)} keys)")
    assert same


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    ap.add_argument(
        "--add-split-grouping-only", action="store_true", help="only add split_grouping_inputs to the existing JSON"
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.add_split_grouping_only:
        add_split_grouping_only(cfg)
        return
    d = cfg["duplicates"]
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    N = len(meta)
    assert N == 6000 and meta["rel_path"].str.contains("classification_task").all(), (
        "only the 6,000 classification images"
    )
    raw = repo_path(cfg["paths"]["raw_dir"])
    out_dir = repo_path(cfg["paths"]["processed_dir"])
    print(f"loading {N} images ...")
    t0 = time.time()
    with ProcessPoolExecutor(cfg["metadata"]["n_workers"]) as ex:
        loaded = list(ex.map(_load, [(str(raw / p), d["size"]) for p in meta["rel_path"]], chunksize=64))
    small = np.stack([s for s, _ in loaded])
    meta = meta.assign(pixel_hash=[h for _, h in loaded])
    np.save(out_dir / "dup_gray64_t1.npy", small)
    vecs, ok = zip(*(normalise(s) for s in small))
    X, valid = np.stack(vecs), np.array(ok)
    zero_norm = meta.loc[~valid, "basename"].tolist()
    print(f"loaded in {time.time() - t0:.1f}s; zero-norm images: {len(zero_norm)}")

    # ---- exact duplicates (sha256 of file, sha256 of decoded pixels)
    g_sha, g_pix = exact_groups(meta["sha256"]), exact_groups(meta["pixel_hash"])
    exact_edges = sorted({(g[0], i) for g in g_sha + g_pix for i in g[1:]})
    sha_set = {frozenset(g) for g in g_sha}
    exact = {
        "sha256_file": exact_report(meta, g_sha),
        "pixel_hash": exact_report(meta, g_pix),
        "pixel_groups_not_sha_groups": sum(frozenset(g) not in sha_set for g in g_pix),
        "note": "pixel_hash = sha256 of the PIL .convert('L') uint8 array + shape; groups that are pixel-identical but not byte-identical are re-encodes",
        "n_images": N,
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_duplicates_exact.json",
        run_id="P1-AUD-005",
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=exact,
        artifacts=[cfg["metadata"]["parquet"]],
    )
    print("exact: sha groups", len(g_sha), "pixel groups", len(g_pix))

    # ---- NCC over D4 on GPU
    dev = setup_gpu(d["allow_tf32"])
    print(f"device {dev}; NCC float32, TF32 {d['allow_tf32']}")
    is_train = (meta["split"] == "train").to_numpy()
    res = all_pairs(X, valid, is_train, d["keep_min"], d["chunk_rows"], d["size"], dev)
    print(f"NCC wall time {res.seconds:.1f}s")

    # symmetry check max_t S[i,j] vs max_t S[j,i] on a random sample of pairs
    import torch

    rng = np.random.default_rng(d["seed"])
    ii = rng.integers(0, N, d["symmetry_sample"])
    jj = rng.integers(0, N, d["symmetry_sample"])
    keep = ii != jj
    A, B = torch.from_numpy(X[ii[keep]]).to(dev), torch.from_numpy(X[jj[keep]]).to(dev)
    sab, _ = pair_scores(A, B, d["size"])
    sba, _ = pair_scores(B, A, d["size"])
    asym = float((sab - sba).abs().max())
    assert asym <= 1e-5, f"max-over-D4 not symmetric: {asym}"
    print(f"symmetry check: max |S[i,j]-S[j,i]| = {asym:.2e} over {int(keep.sum())} pairs")

    # ---- pair table
    p = res.pairs
    a, b = p["idx_a"], p["idx_b"]
    assert len(a) == len(set(zip(a.tolist(), b.tolist()))) and (a < b).all(), "pairs must be unique with i<j"
    m = meta
    pairs = pd.DataFrame(
        {
            "idx_a": a,
            "idx_b": b,
            "basename_a": m["basename"].to_numpy()[a],
            "basename_b": m["basename"].to_numpy()[b],
            "split_a": m["split"].to_numpy()[a],
            "split_b": m["split"].to_numpy()[b],
            "class_a": m["class_code"].to_numpy()[a],
            "class_b": m["class_code"].to_numpy()[b],
            "plane_a": m["plane_code"].to_numpy()[a],
            "plane_b": m["plane_code"].to_numpy()[b],
            "ncc": p["ncc"],
            "transform": np.array(TRANSFORMS, dtype=object)[p["transform"]],
        }
    )
    pairs["pair_type"] = pair_type(pairs["split_a"].to_numpy(), pairs["split_b"].to_numpy())
    pairs["cross_class"] = pairs["class_a"] != pairs["class_b"]
    pairs["cross_plane"] = pairs["plane_a"] != pairs["plane_b"]
    pairs["sha_equal"] = m["sha256"].to_numpy()[a] == m["sha256"].to_numpy()[b]
    pairs["pixel_equal"] = m["pixel_hash"].to_numpy()[a] == m["pixel_hash"].to_numpy()[b]
    pairs["same_size"] = (m["width"].to_numpy()[a] == m["width"].to_numpy()[b]) & (
        m["height"].to_numpy()[a] == m["height"].to_numpy()[b]
    )
    pairs["same_mode"] = m["pil_mode"].to_numpy()[a] == m["pil_mode"].to_numpy()[b]
    pairs["same_qt_hash"] = m["jpeg_qt_hash"].to_numpy()[a] == m["jpeg_qt_hash"].to_numpy()[b]
    pairs = pairs.sort_values(["idx_a", "idx_b"]).reset_index(drop=True)
    pairs.to_parquet(out_dir / "dup_pairs_t1.parquet", index=False)

    nn = pd.DataFrame(
        {
            "basename": m["basename"],
            "split": m["split"],
            "nn_ncc_any": res.nn_any,
            "nn_basename_any": m["basename"].to_numpy()[res.nn_any_idx],
            "nn_transform": np.array(TRANSFORMS, dtype=object)[res.nn_any_t],
            "nn_ncc_train": res.nn_train,
            "nn_basename_train": m["basename"].to_numpy()[res.nn_train_idx],
            "nn_transform_train": np.array(TRANSFORMS, dtype=object)[res.nn_train_t],
        }
    )
    nn.to_parquet(out_dir / "dup_nn_t1.parquet", index=False)

    # ---- candidate clusters (NOT written into metadata.parquet; that is P1.3b)
    cand = pd.DataFrame(
        {"basename": m["basename"], "split": m["split"], "class_code": m["class_code"], "plane_code": m["plane_code"]}
    )
    for t in d["candidates"]:
        cand[f"cluster_{name(t)}"] = cluster_ids(N, edges_at(pairs, t, exact_edges))
    cand.to_parquet(out_dir / "dup_clusters_t1_candidates.parquet", index=False)

    # ---- sweep
    sweep = [sweep_row(meta, pairs, nn, t, exact_edges, d["provisional"]) for t in d["sweep"]]
    q = lambda s: (
        {k: float(np.quantile(s, v)) for k, v in (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99))}
        | {"max": float(np.max(s))}
    )  # noqa: E731
    sp = nn["split"].to_numpy()
    metrics = {
        "provisional_threshold": d["provisional"],
        "threshold_status": "provisional 0.98 - pending Sub-Director visual review (P1.3b)",
        "method": {
            "size": d["size"],
            "interpolation": d["interpolation"],
            "dtype": d["dtype"],
            "tf32": d["allow_tf32"],
            "transforms": list(TRANSFORMS),
            "keep_min": d["keep_min"],
            "device": str(dev),
            "gpu_seconds": res.seconds,
            "note": "non-square images are squashed to 64x64; score = max over D4 of x_a . T(x_b); self-pairs excluded",
        },
        "n_images": N,
        "zero_norm_images": zero_norm,
        "symmetry_check": {"max_abs_asymmetry": asym, "n_pairs": int(keep.sum()), "limit": 1e-5},
        "max_ncc": float(pairs["ncc"].max()),
        "n_pairs_ge_keep_min": len(pairs),
        "sweep": sweep,
        "nn_ncc_quantiles": {
            "train_any": q(nn.loc[sp == "train", "nn_ncc_any"]),
            "test_any": q(nn.loc[sp == "test", "nn_ncc_any"]),
            "train_vs_other_train": q(nn.loc[sp == "train", "nn_ncc_train"]),
            "test_vs_train": q(nn.loc[sp == "test", "nn_ncc_train"]),
        },
        "exact_pairs_in_ncc_table": {
            "n_exact_pairs": int((pairs["sha_equal"] | pairs["pixel_equal"]).sum()),
            "min_ncc_among_exact_pairs": float(pairs.loc[pairs["sha_equal"] | pairs["pixel_equal"], "ncc"].min())
            if (pairs["sha_equal"] | pairs["pixel_equal"]).any()
            else None,
        },
        "split_grouping_inputs": split_grouping_inputs(
            meta, pairs, d["split_grouping_thresholds"], d["split_group_max_pct_train"]
        ),
        "candidate_thresholds": d["candidates"],
        "candidate_cluster_columns": {str(t): f"cluster_{name(t)}" for t in d["candidates"]},
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_duplicates_near.json",
        run_id="P1-AUD-006",
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=[
            "data/processed/dup_pairs_t1.parquet",
            "data/processed/dup_nn_t1.parquet",
            "data/processed/dup_clusters_t1_candidates.parquet",
            "data/processed/dup_gray64_t1.npy",
        ],
    )

    # ---- self-checks printed
    prev = None
    for r in sweep:
        pr = r["pairs"]
        assert (
            pr["train-train"] + pr["test-test"] + pr["train-test"]
            == pr["total"]
            == int((pairs["ncc"] >= r["threshold"]).sum())
        )
        assert prev is None or pr["total"] <= prev, "pair counts must be non-increasing with threshold"
        prev = pr["total"]
    s98 = next(r for r in sweep if r["provisional"])
    w = s98["test_with_train_match"]
    print(f"worked example: % test with a train match at 0.98 = {w['n']}/{w['denominator']} = {w['pct']:.2f}%")
    print(f"max NCC {pairs['ncc'].max():.6f} (<= 1+1e-4: {pairs['ncc'].max() <= 1 + 1e-4})")
    print(f"exact pairs in NCC table: {metrics['exact_pairs_in_ncc_table']}")
    print(
        f"ESCALATION @0.98: train-test images = {w['pct']:.2f}% of test (limit 5%); cross-class pairs = {s98['cross_class_pairs']['total']}; "
        f"largest cluster = {s98['clusters']['largest_cluster_size']} = {s98['clusters']['largest_cluster_pct_of_train']:.2f}% of train"
    )
    for r in sweep:
        print(
            f"  t={r['threshold']:<6} pairs {r['pairs']}  test-with-train {r['test_with_train_match']['pct']:.2f}%  train-in-cluster {r['clusters']['train_images_in_non_singleton']['pct']:.2f}%  cross-class {r['cross_class_pairs']['total']}"
        )


if __name__ == "__main__":
    main()
