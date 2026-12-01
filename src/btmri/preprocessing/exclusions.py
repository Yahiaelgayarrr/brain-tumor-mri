"""P2.1 / P2.1b (D-019 + A10/A11, D-005, D-018): exclusions list, plane_label_noisy flag, exact-duplicate drop flags, missing-value actions.

``python -m btmri.preprocessing.exclusions --config configs/preprocess.yaml``

Writes data/processed/exclusions.csv, adds six columns to metadata.parquet (is_excluded, exclusion_reason, plane_label_noisy,
dedup_group, dedup_drop, dedup_kept_basename) and writes p2_dedup_actions.json (P2-PRE-001) and p2_missing_actions.json
(P2-PRE-002). Nothing is deleted or modified in data/raw; "drop" only means a flag that the split builder will honour.
Idempotent: the six columns are dropped and re-added, the 53 P1 columns are never touched.

Why flags instead of deleting rows: the official test keeps every image as released (paper comparability), and the split
builder (P2.4) needs the full table to compute clean lists.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CLASSES, PLANES = ("gl", "me", "pi", "no"), ("ax", "co", "sa")
NEW_COLS = ["is_excluded", "exclusion_reason", "plane_label_noisy", "dedup_group", "dedup_drop", "dedup_kept_basename"]
N_P1_COLS = 53
EXCL_COLS = ["basename", "split", "class_code", "plane_code", "reason", "evidence"]


class Stop(Exception):
    """An expectation failed: print a QUESTION block (CLAUDE.md §2), do not guess."""


# ---------------------------------------------------------------- exclusions.csv
def build_exclusions(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The 10 excluded images: label conflicts (from label_conflicts.csv) + CT-like cluster (config prefixes)."""
    ex = cfg["exclusions"]
    mi = meta.set_index("basename")
    lc = pd.read_csv(repo_path(ex["label_conflicts_csv"]))
    rows = [
        dict(
            basename=r.basename,
            split=r.split,
            class_code=r.class_code,
            plane_code=r.plane_code,
            reason="label_conflict",
            evidence=f"{ex['label_conflicts_csv']}; partner={r.partner_basename}",
        )
        for r in lc.itertuples()
    ]
    ct = []
    for p in ex["ct_prefixes"]:
        hit = meta.loc[meta["basename"].str.startswith(f"brisc2025_{p}_"), "basename"].tolist()
        if len(hit) != 1:
            raise Stop(f"CT prefix {p} resolves to {len(hit)} basenames (expected 1): {hit}")
        ct.append(hit[0])
    clusters = {mi.at[b, "dup_cluster_t1"] for b in ct}
    if len(clusters) != 1:
        raise Stop(f"the 4 CT images are in {len(clusters)} dup_cluster_t1 clusters: {clusters}")
    cl = clusters.pop()
    members = set(meta.loc[meta["dup_cluster_t1"] == cl, "basename"])
    if cl != ex["ct_expected_cluster"] or members != set(ct):
        raise Stop(
            f"cluster {cl} has members {sorted(members)}; expected exactly {sorted(ct)} ({ex['ct_expected_cluster']})"
        )
    for b in ct:
        r = mi.loc[b]
        rows.append(
            dict(
                basename=b,
                split=r["split"],
                class_code=r["class_code"],
                plane_code=r["plane_code"],
                reason="non_mri_ct",
                evidence=f"{ex['ct_evidence']}; cluster={cl}",
            )
        )
    rows += ct_review_rows(meta, cfg, {r["basename"] for r in rows})
    df = (
        pd.DataFrame(rows, columns=EXCL_COLS)
        .sort_values(["split", "reason", "basename"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    e = ex["expected"]
    got = {"total": len(df), "train": int((df.split == "train").sum()), "test": int((df.split == "test").sum())}
    for s in ("train", "test"):
        for r in ("label_conflict", "non_mri_ct"):
            got[f"{s}_{r}"] = int(((df.split == s) & (df.reason == r)).sum())
    if not df["basename"].is_unique or any(got[k] != v for k, v in e.items()):
        raise Stop(f"exclusion counts {got} != expected {e}")
    return df


def review_figure(round_: int, tile: str) -> str:
    """Gallery figure that shows a reviewed tile: C -> p2_ct_candidates.png, D01-D80 -> _r2, D81+ -> _r2b, E01-E80 -> _r3, E81+ -> _r3b."""
    if round_ == 1:
        return "p2_ct_candidates.png"
    k = int(tile[1:])
    return f"p2_ct_candidates_r{round_}{'' if k <= 80 else 'b'}.png"


def ct_review_rows(meta: pd.DataFrame, cfg: dict, already: set[str]) -> list[dict]:
    """A10/A11: every image with verdict `ct` in configs/ct_review.yaml -> reason non_mri_ct, with per-image evidence.

    Selection is only the visual verdict (no filename-range rule, A11 condition 3). The numbers in the evidence string come from
    ct_scores.parquet (class-blind scores); a basename that is already excluded (c00260, label conflict) is a STOP.
    """
    ex = cfg["exclusions"]
    rev = pd.DataFrame(yaml.safe_load(repo_path(ex["ct_review_file"]).read_text())["reviews"])
    if not rev["basename"].is_unique:
        raise Stop("duplicate basename in ct_review.yaml")
    ct = rev[rev["verdict"] == "ct"]
    miss = set(ct["basename"]) - set(meta["basename"])
    both = set(ct["basename"]) & already
    if miss or both:
        raise Stop(
            f"ct verdicts not in metadata: {sorted(miss)}; already excluded (c00260/label conflict): {sorted(both)}"
        )
    sc_path = repo_path(ex["ct_scores_parquet"])
    if not sc_path.exists():
        raise Stop(f"{ex['ct_scores_parquet']} missing: run `make ct-screen ct-screen-r3` first (evidence source)")
    sc = pd.read_parquet(sc_path).set_index("basename")
    mi = meta.set_index("basename")
    rows = []
    for r in ct.itertuples():
        s = sc.loc[r.basename]
        rows.append(
            dict(
                basename=r.basename,
                split=mi.at[r.basename, "split"],
                class_code=mi.at[r.basename, "class_code"],
                plane_code=mi.at[r.basename, "plane_code"],
                reason="non_mri_ct",
                evidence=f"{ex['ct_review_file']}; round={r.round}; tile={r.tile}; figure={review_figure(int(r.round), r.tile)}; "
                f"ring={s['ring']:.2f}; cos_confirmed={s['max_cos_confirmed']:.2f}; nearest={s['nearest_confirmed']}",
            )
        )
    return rows


# ---------------------------------------------------------------- plane_label_noisy
def plane_noisy(meta: pd.DataFrame, pairs: pd.DataFrame, threshold: float, expected: dict) -> tuple[pd.Series, dict]:
    """True for images in a cross-plane tier-1 pair (NCC >= locked threshold), the 29 pairs / 43 images of P1."""
    cp = pairs[pairs["cross_plane"] & (pairs["ncc"] >= threshold)]
    names = set(cp["basename_a"]) | set(cp["basename_b"])
    if len(cp) != expected["pairs"] or len(names) != expected["images"]:
        raise Stop(f"cross-plane pairs={len(cp)} images={len(names)}, expected {expected}")
    flag = meta["basename"].isin(names)
    sub = meta[flag]
    rep = {
        "n_pairs": len(cp),
        "n_images": int(flag.sum()),
        "ncc_threshold": threshold,
        "per_split": {k: int(v) for k, v in sub["split"].value_counts().items()},
        "per_split_plane_class": {
            s: {
                p: {c: int(((sub.split == s) & (sub.plane_code == p) & (sub.class_code == c)).sum()) for c in CLASSES}
                for p in PLANES
            }
            for s in ("train", "test")
        },
    }
    return flag, rep


# ---------------------------------------------------------------- exact duplicates
def _pixel_hash(path: str) -> str:
    """sha256 of the decoded single-channel uint8 image + its shape (L and RGB storage of the same pixels agree)."""
    a = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def pixel_hashes(meta: pd.DataFrame, raw: Path, workers: int = 8) -> list[str]:
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_pixel_hash, [str(raw / p) for p in meta["rel_path"]], chunksize=64))


def groups_of(keys: pd.Series) -> list[list[int]]:
    """Positional index groups (size >= 2) of equal keys."""
    return [sorted(v.tolist()) for v in keys.groupby(keys).indices.values() if len(v) >= 2]


def union_groups(n: int, *group_lists: list[list[int]]) -> list[list[int]]:
    """Union-find over several grouping definitions; returns merged groups (size >= 2), members ascending, by first member."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for gl in group_lists:
        for g in gl:
            for m in g[1:]:
                parent[find(m)] = find(g[0])
    out: dict[int, list[int]] = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return sorted([sorted(v) for v in out.values() if len(v) >= 2], key=lambda x: x[0])


def dedup_flags(meta: pd.DataFrame, pix: list[str], excluded: pd.Series, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Exact-duplicate groups inside the official-train pool (not excluded); keep smallest `index`, flag the rest."""
    d = cfg["exclusions"]["dedup"]
    m = meta.assign(pixel_hash=pix, _ex=excluded.to_numpy()).reset_index(drop=True)
    pool_pos = np.flatnonzero((m["split"] == d["pool_split"]) & ~m["_ex"])
    p = m.iloc[pool_pos].reset_index(drop=True)
    g_sha, g_pix = groups_of(p["sha256"]), groups_of(p["pixel_hash"])
    g_all = union_groups(len(p), g_sha, g_pix)
    # P1 comparison: same pixel definition over ALL 6,000 images
    g_pix_all = groups_of(m["pixel_hash"])
    g_sha_all = groups_of(m["sha256"])
    out = pd.DataFrame(
        {
            "dedup_group": pd.array([pd.NA] * len(m), dtype="string"),
            "dedup_drop": False,
            "dedup_kept_basename": pd.array([pd.NA] * len(m), dtype="string"),
        },
        index=m.index,
    )
    clusters, records = [], []
    mask_cmp = {"n_identical": 0, "n_different": 0, "n_not_applicable_no_tumor": 0}
    raw = repo_path(cfg["paths"]["raw_dir"])
    for gi, g in enumerate(g_all):
        rows = p.iloc[g].sort_values("index")
        keep, drops = rows.iloc[0], rows.iloc[1:]
        if rows["class_code"].nunique() > 1:
            raise Stop(f"exact group {gi} is multi-class (new label conflict): {rows['basename'].tolist()}")
        if rows["dup_cluster_t1"].nunique() > 1:
            raise Stop(f"exact group {gi} spans clusters {rows['dup_cluster_t1'].unique().tolist()}")
        clusters.append(keep["dup_cluster_t1"])
        gid = f"x{gi:04d}"
        in_sha = bool(rows["sha256"].nunique() == 1)
        for r in rows.itertuples():
            pos = int(np.flatnonzero(m["basename"].to_numpy() == r.basename)[0])
            out.at[pos, "dedup_group"] = gid
            if r.basename != keep["basename"]:
                out.at[pos, "dedup_drop"] = True
                out.at[pos, "dedup_kept_basename"] = keep["basename"]
                ident = None
                if r.class_code != "no":
                    a = np.asarray(Image.open(raw / r.mask_rel_path).convert("L")) > d["mask_binarize"]
                    b = np.asarray(Image.open(raw / keep["mask_rel_path"]).convert("L")) > d["mask_binarize"]
                    ident = bool(a.shape == b.shape and (a == b).all())
                    mask_cmp["n_identical" if ident else "n_different"] += 1
                else:
                    mask_cmp["n_not_applicable_no_tumor"] += 1
                records.append(
                    {
                        "dropped": r.basename,
                        "kept": keep["basename"],
                        "group": gid,
                        "class": r.class_code,
                        "plane": r.plane_code,
                        "definition": "sha256_file" if in_sha else "pixel_only",
                        "mask_identical": ident,
                    }
                )
    if out["dedup_drop"][m["_ex"].to_numpy()].any() or out["dedup_group"][m["_ex"].to_numpy()].notna().any():
        raise Stop("an excluded image is in an exact group")
    if out["dedup_drop"][m["split"].to_numpy() == "test"].any():
        raise Stop("an official-test image is flagged")
    dropped = pd.DataFrame(records)
    # record only: official test and train<->test (all images, incl. excluded)
    sp = m["split"].to_numpy()
    all_groups = union_groups(len(m), g_sha_all, g_pix_all)
    test_only = [g for g in all_groups if set(sp[g]) == {"test"}]
    cross = [g for g in all_groups if set(sp[g]) == {"train", "test"}]
    info = {
        "pool_size": len(p),
        "n_groups_sha256": len(g_sha),
        "n_groups_pixel": len(g_pix),
        "n_groups_union": len(g_all),
        "n_pixel_groups_beyond_sha256": len(g_all) - len(g_sha),
        "pixel_groups_all_6000": len(g_pix_all),
        "p1_pixel_hash_groups": d["p1_pixel_hash_groups"],
        "n_pixel_groups_beyond_p1_pixel_hash": len(g_pix_all) - d["p1_pixel_hash_groups"],
        "n_clusters_involved": len(set(clusters)),
        "n_redundant_copies_sha256": sum(len(g) - 1 for g in g_sha),
        "n_redundant_copies_union": sum(len(g) - 1 for g in g_all),
        "mask_comparison_dropped_vs_kept": mask_cmp,
        "official_test_exact_groups_kept": {
            "n_groups": len(test_only),
            "groups": [m["basename"].iloc[g].tolist() for g in test_only],
        },
        "train_test_exact": {
            "n_groups": len(cross),
            "n_test_images": int(sum((sp[g] == "test").sum() for g in cross)),
            "note": "counted over all images incl. excluded; handled by clean lists in P2.4, not by dropping",
        },
    }
    return pd.concat([m[["basename"]], out], axis=1).set_index("basename"), {"info": info, "dropped": dropped}


def dedup_resolution(old: pd.DataFrame, new: pd.DataFrame) -> list[dict]:
    """Exact-duplicate groups of the previous run that contain a newly excluded image, and how the new run resolved them.

    Rule (P2.1b): exclusion wins; the remaining non-excluded members form the group and the smallest `index` is the keeper. A group
    left with a single member is no longer a duplicate group (nothing to drop).
    """
    if "dedup_group" not in old.columns:
        return []
    out = []
    now_ex = set(new.loc[new["is_excluded"], "basename"])
    o = old[old["dedup_group"].notna()]
    for gid, g in o.groupby("dedup_group"):
        hit = sorted(set(g["basename"]) & now_ex)
        if not hit:
            continue
        rest = g[~g["basename"].isin(now_ex)]
        nw = new.set_index("basename").loc[rest["basename"]]
        out.append(
            {
                "old_group": gid,
                "members": g["basename"].tolist(),
                "newly_excluded": hit,
                "old_keeper": g.loc[~g["dedup_drop"], "basename"].tolist(),
                "remaining_members": rest["basename"].tolist(),
                "new_groups": sorted(set(nw["dedup_group"].dropna())),
                "new_keeper": nw.index[~nw["dedup_drop"] & nw["dedup_group"].notna()].tolist(),
                "resolution": "exclusion wins; group dissolved (single member left)"
                if len(rest) < 2
                else "exclusion wins; remaining members regrouped, keeper = min index",
            }
        )
    return out


# ---------------------------------------------------------------- missing-value actions
ACTIONS = {
    "label_conflict_same_picture_two_labels": ("excluded (exclusions.csv)", "label_conflict"),
    "raw_mask_non_binary_ringing": ("binarize_at_127 (P2.2)", None),
    "plane_label_inconsistency_cross_plane_pair_ge_0.98": ("flag_only (plane_label_noisy)", None),
    "brain_frac_below_0.20": ("none (kept; crop-fallback review in P2.2)", None),
    "mask_multi_component": ("none (kept; informational for D-015)", None),
}


def missing_actions(cfg: dict, excl: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """One row per P1 image-issue category: count, share of population, action taken, rubric < 5% verdict."""
    p1 = load_json(repo_path(cfg["paths"]["metrics_dir"]) / "p1_missing_summary.json")["metrics"]
    rows = []
    for c in p1["image_issue_categories"]:
        name, n, pop = c["category"], c["n"], c["population"]
        action = ACTIONS.get(name, ("none", None))[0] if n else "none"
        # class share: the category's per-class counts over each class's own population
        shares = {}
        for cls in CLASSES:
            tot = sum(c["per_split_class"][s][cls] for s in ("train", "test"))
            cpop = int((meta["class_code"] == cls).sum())
            shares[cls] = {"n": tot, "class_population": cpop, "pct_of_class": 100 * tot / cpop}
        pct = 100 * n / pop
        rows.append(
            {
                "category": name,
                "n": n,
                "population": pop,
                "pct_of_population": pct,
                "per_class": shares,
                "action": action,
                "rule_lt_5pct": {
                    "below_5pct": pct < 5.0,
                    "deletion_applied": False,
                    "verdict": (
                        "nothing to delete"
                        if n == 0
                        else "< 5%: deletion would be allowed by the rubric, but the decision record prescribes the action above"
                        if pct < 5.0
                        else ">= 5%: rubric forbids deletion; action above"
                    ),
                },
            }
        )
    n_removed = len(excl)
    ct = excl[excl["reason"] == "non_mri_ct"]
    return {
        "categories": rows,
        "exclusion_categories": {
            "label_conflict": {
                f"{s}/{c}": int(v)
                for (s, c), v in excl[excl["reason"] == "label_conflict"]
                .groupby(["split", "class_code"])
                .size()
                .items()
            },
            "non_mri_ct": {f"{s}/{c}": int(v) for (s, c), v in ct.groupby(["split", "class_code"]).size().items()},
        },
        "rows_removed_by_missing_value_handling_beyond_exclusions": 0,
        "statement": f"Nothing is dropped for missing or corrupt data beyond the {n_removed} D-019 exclusions ({len(excl) - len(ct)} label conflicts, {len(ct)} non-MRI CT incl. A10/A11); "
        "unreadable, mask-less, empty-mask, ambiguous-mask and size-mismatch categories are all 0. Exact duplicates are a separate action (p2_dedup_actions.json).",
        "total_true_missing_cells_p1": p1["total_true_missing_cells"],
    }


def load_json(p: Path) -> dict:
    import json

    with open(p) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- main
def run(cfg: dict) -> dict:
    meta_path = repo_path(cfg["paths"]["metadata_parquet"])
    meta = pd.read_parquet(meta_path)
    old_meta = (
        meta[["basename", "dedup_group", "dedup_drop"]].copy() if "dedup_group" in meta.columns else pd.DataFrame()
    )
    later = meta[
        [c for c in meta.columns[N_P1_COLS:] if c not in NEW_COLS]
    ]  # columns added by later P2 tasks stay in place after ours
    meta = meta.iloc[:, :N_P1_COLS]  # idempotent: our six columns are rebuilt below
    if meta.shape != (6000, N_P1_COLS) or any(c in NEW_COLS for c in meta.columns):
        raise Stop(f"metadata shape {meta.shape} != (6000, {N_P1_COLS}) or P2.1 columns inside the P1 block")
    ex = cfg["exclusions"]
    excl = build_exclusions(meta, cfg)
    excl.to_csv(repo_path(cfg["paths"]["processed_dir"]) / "exclusions.csv", index=False)
    thr = load_config(cfg["audit_config"])["duplicates"]["locked_threshold"]
    pairs = pd.read_parquet(repo_path(ex["dup_pairs_parquet"]))
    noisy, noisy_rep = plane_noisy(meta, pairs, thr, ex["plane_noisy_expected"])
    is_ex = meta["basename"].isin(excl["basename"])
    reason = meta["basename"].map(excl.set_index("basename")["reason"])
    pix = pixel_hashes(meta, repo_path(cfg["paths"]["raw_dir"]))
    dd, dres = dedup_flags(meta, pix, is_ex, cfg)
    new = pd.DataFrame(
        {
            "is_excluded": is_ex.to_numpy(),
            "exclusion_reason": reason.astype("string").to_numpy(),
            "plane_label_noisy": noisy.to_numpy(),
        },
        index=meta.index,
    )
    new["dedup_group"] = dd["dedup_group"].to_numpy()
    new["dedup_drop"] = dd["dedup_drop"].to_numpy().astype(bool)
    new["dedup_kept_basename"] = dd["dedup_kept_basename"].to_numpy()
    out = pd.concat([meta, new, later], axis=1)
    out.to_parquet(meta_path, index=False)
    chk = pd.read_parquet(meta_path)
    assert len(chk) == 6000 and list(chk.columns[N_P1_COLS : N_P1_COLS + len(NEW_COLS)]) == NEW_COLS
    res = dedup_resolution(old_meta, chk) if len(old_meta) else []
    pool_hash = chk.assign(_p=pix).groupby("_p")["basename"].apply(list)
    twins = [
        {"excluded": b, "same_pixels_as": [o for o in pool_hash[pix[i]] if o != b]}
        for i, b in enumerate(chk["basename"])
        if chk["is_excluded"].iat[i] and len(pool_hash[pix[i]]) > 1
    ]
    return {
        "meta": chk,
        "excl": excl,
        "noisy": noisy_rep,
        "dedup": dres,
        "pix_n_unique": len(set(pix)),
        "dedup_resolution": res,
        "excluded_with_pixel_twin": twins,
    }


def arithmetic(meta: pd.DataFrame) -> dict:
    tr = meta[meta["split"] == "train"]
    n_ex, n_drop = int(tr["is_excluded"].sum()), int(tr["dedup_drop"].sum())
    n_rem = int((~tr["is_excluded"] & ~tr["dedup_drop"]).sum())
    te = meta[meta["split"] == "test"]
    assert len(tr) == n_ex + n_drop + n_rem == 5000
    return {
        "official_train": len(tr),
        "excluded": n_ex,
        "dedup_dropped": n_drop,
        "remaining": n_rem,
        "official_test": len(te),
        "official_test_excluded_rows_kept_as_released": int(te["is_excluded"].sum()),
        "official_test_dropped": int(te["dedup_drop"].sum()),
        "identity": "5000 = excluded + dedup_dropped + remaining (train side)",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    cfg = load_config(ap.parse_args().config)
    try:
        r = run(cfg)
    except Stop as e:
        print(f"===== QUESTION =====\nTASK: P2.1b\nBLOCKER: {e}\n====================")
        sys.exit(2)
    meta, dres = r["meta"], r["dedup"]
    ar = arithmetic(meta)
    d = dres["dropped"]
    per = (
        {c: {p: int(((d["class"] == c) & (d["plane"] == p)).sum()) for p in PLANES} for c in CLASSES} if len(d) else {}
    )
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    arts = ["data/processed/exclusions.csv", "data/processed/metadata.parquet"]
    write_metrics_json(
        mdir / "p2_dedup_actions.json",
        run_id="P2-PRE-001",
        phase=2,
        task="PRE",
        cfg=cfg,
        split="official_train",
        artifacts=arts,
        metrics={
            "definitions": {
                "sha256_file": "sha256 of the file bytes (metadata.sha256)",
                "pixel_identical": "sha256 of the decoded single-channel uint8 (PIL convert('L')) array + shape",
                "exact_group": "union of both; keep the smallest `index`, flag the others dedup_drop=True",
                "pool": "official train, is_excluded == False (local interpretation C1: flag before the split on the train side; "
                "exact copies share a split group so never cross dev/internal-test)",
            },
            **dres["info"],
            "n_dropped": len(d),
            "dropped_per_class_plane": per,
            "dropped_pairs": d.to_dict("records"),
            "arithmetic": ar,
            "plane_label_noisy_overlap_with_dropped": int(meta.loc[meta["dedup_drop"], "plane_label_noisy"].sum()),
            "exclusions": {
                "n": len(r["excl"]),
                "per_split_reason": {
                    f"{s}/{k}": int(v) for (s, k), v in r["excl"].groupby(["split", "reason"]).size().items()
                },
            },
            "plane_label_noisy": r["noisy"],
            "p2_1b_exclusion_change": {
                "groups_touching_a_newly_excluded_image": r["dedup_resolution"],
                "n_groups_touching": len(r["dedup_resolution"]),
                "excluded_images_with_an_exact_pixel_twin_anywhere": r["excluded_with_pixel_twin"],
                "rule": "exclusion wins; remaining members regroup, keeper = smallest index",
            },
        },
    )
    write_metrics_json(
        mdir / "p2_missing_actions.json",
        run_id="P2-PRE-002",
        phase=2,
        task="PRE",
        cfg=cfg,
        split="all",
        artifacts=arts,
        metrics=missing_actions(cfg, r["excl"], meta),
    )
    print("exclusions:", len(r["excl"]), "| plane_label_noisy:", int(meta["plane_label_noisy"].sum()))
    print("official train 5000 = excluded %(excluded)d + dropped %(dedup_dropped)d + remaining %(remaining)d" % ar)
    print("official test:", ar["official_test"], "dropped:", ar["official_test_dropped"])
    print(
        "groups: sha",
        dres["info"]["n_groups_sha256"],
        "pixel",
        dres["info"]["n_groups_pixel"],
        "union",
        dres["info"]["n_groups_union"],
    )
    print("mask comparison:", dres["info"]["mask_comparison_dropped_vs_kept"])


if __name__ == "__main__":
    main()
