"""P2.4 splits (D-018 + A9, D-006, D-007, D-019 + A10/A11): internal-test hold-out, dev folds, official clean lists, roles, guards.

``python -m btmri.data.splits --config configs/splits.yaml``  (after ``make groups``; ``make splits``)

Vocabulary, one sentence each:
* *pool*: official-train images that may be used for modelling = train minus excluded (D-019) minus exact-duplicate drops (C1);
* *internal-test*: one grouped fifth of the pool, set aside and never used for fitting, selection, calibration or thresholds (L1, L5);
* *dev*: the other four fifths; split again into 5 grouped, class-stratified folds (fold 0 = selection fold, L2);
* *clean-t1 / clean-t2*: official-test images (excluded ones removed) that have no tier-1 / no split-grouping look-alike in official train.

Why groups: a "group" (``split_group``) is a connected set of copies / neighbouring slices of one subject, so a whole group lands on one
side of every split and a model cannot be tested on a near-copy of something it trained on. ``StratifiedGroupKFold`` keeps groups whole and
class shares as equal as it can.

Nothing here fits anything on a test image (L1): the internal-test is only *listed* (rows of the pool), the official-test only gets flags
computed from group ids that were built before this module exists. The guarded loaders below refuse to hand out either test set unless the
caller passes ``final=True`` (CLAUDE.md L5); nothing in the repository calls them with ``final=True`` yet.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json

CLASSES = ("gl", "me", "pi", "no")
PLANES = ("ax", "co", "sa")
ROLES = ("dev", "internal_test", "official_test", "excluded", "dropped_duplicate")
RUN_ID = "P2-SPL-006"
CONFIG_DEFAULT = "configs/splits.yaml"
LIST_COLS = ["basename", "class_code", "plane_code", "split_group", "plane_label_noisy", "has_mask"]
CLEAN_COLS = ["basename", "class_code", "plane_code", "split_group_all", "dup_cluster_t1u"]


class SplitCheckError(RuntimeError):
    """A D-018 / D-006 acceptance check failed: the caller must STOP and print a QUESTION block (CLAUDE.md §2)."""


# ============================================================================================ small helpers
def share_table(df: pd.DataFrame, col: str, cats: tuple[str, ...]) -> dict:
    """{category: {"n": count, "share": fraction of len(df)}} (share = 0 for an empty frame)."""
    n = len(df)
    vc = df[col].value_counts()
    return {c: {"n": int(vc.get(c, 0)), "share": (int(vc.get(c, 0)) / n if n else 0.0)} for c in cats}


def l1(a: dict, b: dict) -> float:
    """L1 distance between two share tables (sum over categories of |share_a - share_b|, fractions)."""
    return float(sum(abs(a[c]["share"] - b[c]["share"]) for c in a))


def max_abs_delta_pp(a: dict, b: dict) -> float:
    """Largest |share_a - share_b| over categories, in percentage points."""
    return float(100 * max(abs(a[c]["share"] - b[c]["share"]) for c in a))


def grouped_folds(df: pd.DataFrame, n_splits: int, seed: int) -> np.ndarray:
    """Fold id (0..n_splits-1) per row from ``StratifiedGroupKFold(shuffle=True)`` on class_code with split_group groups.

    ``df`` must already be sorted deterministically (the caller sorts by basename), because the fold assignment depends on row order.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1, dtype=int)
    for k, (_, te) in enumerate(sgkf.split(df, df["class_code"].to_numpy(), df["split_group"].to_numpy())):
        fold[te] = k
    assert (fold >= 0).all()
    return fold


def describe_set(df: pd.DataFrame) -> dict:
    """Counts and shares of one set: n, class × plane counts, class/plane shares, task subsets, number of split groups."""
    return {
        "n": int(len(df)),
        "class": share_table(df, "class_code", CLASSES),
        "plane": share_table(df, "plane_code", PLANES),
        "class_x_plane": {
            c: {p: int(((df["class_code"] == c) & (df["plane_code"] == p)).sum()) for p in PLANES} for c in CLASSES
        },
        "n_tumor_images_segmentation_subset": int(((df["class_code"] != "no") & df["has_mask"]).sum()),
        "n_tumor_images": int((df["class_code"] != "no").sum()),
        "n_plane_classifier_usable": int((~df["plane_label_noisy"]).sum()),
        "n_split_groups": int(df["split_group"].nunique()),
    }


# ============================================================================================ build
@dataclass
class Splits:
    """Everything P2.4 produces, before anything is written."""

    meta: pd.DataFrame  # the 6,000-row table with role / fold / clean_t1 / clean_t2 added
    internal_test: pd.DataFrame
    folds: pd.DataFrame
    clean_t1: pd.DataFrame
    clean_t2: pd.DataFrame
    info: dict = field(default_factory=dict)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise SplitCheckError(msg)


def build_splits(meta: pd.DataFrame, cfg: dict) -> Splits:
    """Pure function: metadata + config -> internal-test, dev folds, clean lists, roles and the evidence dict (no I/O)."""
    sc = cfg["splits"]
    tol, min_cls = float(sc["balance_tol_pp"]), int(sc["min_class_internal_test"])
    meta = meta.copy()
    _check(meta["basename"].is_unique and len(meta) == 6000, "metadata must have 6,000 unique basenames")
    is_train, is_test = (meta["split"] == "train").to_numpy(), (meta["split"] == "test").to_numpy()
    ex, dr = meta["is_excluded"].to_numpy().astype(bool), meta["dedup_drop"].to_numpy().astype(bool)
    _check(not (ex & dr).any(), "an image is both excluded and dedup-dropped (C1 expects disjoint sets)")
    _check(not (dr & is_test).any(), "official-test images must never be dedup-dropped (D-019 item 3)")

    # ---- step 2: pool
    pool = meta[is_train & ~ex & ~dr].sort_values("basename").reset_index(drop=True)
    pc = {c: int((pool["class_code"] == c).sum()) for c in CLASSES}
    _check(
        len(pool) == sc["pool_expected"] and pc == dict(sc["pool_expected_per_class"]),
        f"pool is {len(pool)} {pc}, expected {sc['pool_expected']} {sc['pool_expected_per_class']}",
    )
    _check(pool["split_group"].notna().all(), "pool image without split_group")
    pool_cls, pool_pln = share_table(pool, "class_code", CLASSES), share_table(pool, "plane_code", PLANES)

    # ---- step 3: internal-test = the candidate fold with the class shares closest to the pool
    cand_fold = grouped_folds(pool, int(sc["n_splits"]), int(sc["seed"]))
    cands = []
    for k in range(int(sc["n_splits"])):
        d = pool[cand_fold == k]
        cs, ps = share_table(d, "class_code", CLASSES), share_table(d, "plane_code", PLANES)
        cands.append(
            {
                "candidate_fold": k,
                "n": int(len(d)),
                "n_per_class": {c: cs[c]["n"] for c in CLASSES},
                "class_share": {c: cs[c]["share"] for c in CLASSES},
                "class_l1_to_pool": l1(cs, pool_cls),
                "class_l1_rounded_1e-4": round(l1(cs, pool_cls), 4),
                "plane_share": {p: ps[p]["share"] for p in PLANES},
                "plane_l1_to_pool": l1(ps, pool_pln),
            }
        )
    chosen = min(cands, key=lambda r: (r["class_l1_rounded_1e-4"], r["plane_l1_to_pool"], r["candidate_fold"]))
    ties = [r["candidate_fold"] for r in cands if r["class_l1_rounded_1e-4"] == chosen["class_l1_rounded_1e-4"]]
    reason = (
        f"candidate fold {chosen['candidate_fold']} has the smallest class-share L1 distance to the pool ({chosen['class_l1_rounded_1e-4']:.4f})"
        + (
            f"; {len(ties)} candidates tied at that value, plane-share L1 broke the tie ({chosen['plane_l1_to_pool']:.4f})"
            if len(ties) > 1
            else "; no tie"
        )
    )
    is_int = cand_fold == chosen["candidate_fold"]
    internal, dev = pool[is_int].copy(), pool[~is_int].copy().reset_index(drop=True)
    int_cls, dev_cls = share_table(internal, "class_code", CLASSES), share_table(dev, "class_code", CLASSES)
    _check(
        all(int_cls[c]["n"] >= min_cls for c in CLASSES),
        f"internal-test class below {min_cls}: { {c: int_cls[c]['n'] for c in CLASSES} } (D-018 revisit trigger)",
    )
    d_int = max_abs_delta_pp(int_cls, dev_cls)
    _check(
        d_int <= tol, f"internal-test vs dev class share differs by {d_int:.2f} pp > {tol} pp (D-018 revisit trigger)"
    )
    _check(not set(internal["split_group"]) & set(dev["split_group"]), "a split group spans dev and internal-test")

    # ---- step 4: dev folds (same recipe, dev only); fold 0 = selection fold
    dev["fold"] = grouped_folds(dev, int(sc["n_splits"]), int(sc["seed"]))
    _check(not (dev.groupby("split_group")["fold"].nunique() > 1).any(), "a split group spans two dev folds")
    folds_info, fold_delta = {}, {}
    for k in range(int(sc["n_splits"])):
        d = dev[dev["fold"] == k]
        fold_delta[str(k)] = max_abs_delta_pp(share_table(d, "class_code", CLASSES), dev_cls)
        folds_info[str(k)] = describe_set(d) | {
            "max_abs_class_delta_vs_dev_pp": fold_delta[str(k)],
            "max_abs_plane_delta_vs_dev_pp": max_abs_delta_pp(
                share_table(d, "plane_code", PLANES), share_table(dev, "plane_code", PLANES)
            ),
        }
    _check(
        max(fold_delta.values()) <= tol,
        f"a dev fold's class share differs from dev by {max(fold_delta.values()):.2f} pp > {tol} pp: {fold_delta}",
    )

    # ---- step 5: clean lists (excluded images never appear; they stay only in the official row)
    train_all, test_all = meta[is_train], meta[is_test]
    t1_train, t2_train = (
        set(train_all["dup_cluster_t1u"]),
        set(train_all["split_group_all"]),
    )  # every official-train image counts (conservative)
    c1 = ~ex & is_test & ~meta["dup_cluster_t1u"].isin(t1_train).to_numpy()
    c2 = ~ex & is_test & ~meta["split_group_all"].isin(t2_train).to_numpy()
    _check(bool((c2 <= c1).all()), "clean-t2 is not a subset of clean-t1")

    # ---- step 6: roles / fold / clean flags in the metadata
    role = np.full(len(meta), "", dtype=object)
    role[is_test] = "official_test"
    role[is_train & dr] = "dropped_duplicate"
    role[is_train & ex] = "excluded"
    key = dict(zip(meta["basename"], range(len(meta))))
    role[[key[b] for b in internal["basename"]]] = "internal_test"
    role[[key[b] for b in dev["basename"]]] = "dev"
    _check((role != "").all(), "an image has no role")
    fold = pd.array([pd.NA] * len(meta), dtype="Int64")
    fold[[key[b] for b in dev["basename"]]] = dev["fold"].to_numpy()
    meta["role"] = pd.array(role, dtype="string")
    meta["fold"] = fold
    meta["clean_t1"] = pd.array(np.where(is_test, c1, pd.NA), dtype="boolean")
    meta["clean_t2"] = pd.array(np.where(is_test, c2, pd.NA), dtype="boolean")

    # ---- step 7: tables
    by = lambda d, cols: d[cols].sort_values("basename").reset_index(drop=True)  # noqa: E731
    internal_df, folds_df = by(internal, LIST_COLS), by(dev, LIST_COLS + ["fold"])
    cl1, cl2 = by(meta[c1], CLEAN_COLS), by(meta[c2], CLEAN_COLS)

    # ---- step 9: evidence
    role_s = meta["role"]
    roles_info = {
        r: describe_set(meta[role_s == r].assign(split_group=lambda d: d["split_group"].fillna(d["split_group_all"])))
        for r in ROLES
    }
    off, off_ne = test_all, test_all[~test_all["is_excluded"]]
    clean_sets = {
        "official_as_released": off,
        "official_non_excluded": off_ne,
        "clean_t1": meta[c1],
        "clean_t2": meta[c2],
    }
    cinfo = {
        k: {
            "n": int(len(v)),
            "class": share_table(v, "class_code", CLASSES),
            "plane": share_table(v, "plane_code", PLANES),
            "class_x_plane": describe_set(v.assign(split_group=v["split_group_all"]))["class_x_plane"],
            "n_split_groups_all": int(v["split_group_all"].nunique()),
            "n_tier1_clusters": int(v["dup_cluster_t1u"].nunique()),
        }
        for k, v in clean_sets.items()
    }
    kept = {
        t: {
            c: {
                "n": cinfo[t]["class"][c]["n"],
                "of_non_excluded_official": cinfo["official_non_excluded"]["class"][c]["n"],
                "share_kept": cinfo[t]["class"][c]["n"] / cinfo["official_non_excluded"]["class"][c]["n"],
            }
            for c in CLASSES
        }
        for t in ("clean_t1", "clean_t2")
    }
    n_ex_tr, n_dr = int((is_train & ex).sum()), int((is_train & dr).sum())
    arith = {
        "dev": len(dev),
        "internal_test": len(internal),
        "excluded_train": n_ex_tr,
        "dropped_duplicates": n_dr,
        "sum_official_train": len(dev) + len(internal) + n_ex_tr + n_dr,
        "official_train_expected": 5000,
        "official_test_total": int(is_test.sum()),
        "official_test_non_excluded": int(len(off_ne)),
        "official_test_excluded_flagged": int(is_test.sum() - len(off_ne)),
        "all_images": len(meta),
    }
    _check(
        arith["sum_official_train"] == 5000
        and arith["official_test_total"] == 1000
        and arith["official_test_non_excluded"] + arith["official_test_excluded_flagged"] == 1000
        and arith["official_test_non_excluded"] == sc["official_test_non_excluded_expected"],
        f"arithmetic identities fail: {arith}",
    )
    info = {
        "pool": {
            "n": len(pool),
            "class": pool_cls,
            "plane": pool_pln,
            "n_split_groups": int(pool["split_group"].nunique()),
        },
        "internal_test_candidates": cands,
        "internal_test_choice": {
            "chosen_candidate_fold": chosen["candidate_fold"],
            "reason": reason,
            "tied_candidates": ties,
            "rule": "min class-share L1 to pool (rounded 1e-4); tie-break min plane-share L1; then lowest fold index",
        },
        "roles": roles_info,
        "folds": folds_info,
        "dev_overall": roles_info["dev"],
        "balance": {
            "tolerance_pp": tol,
            "internal_test_vs_dev_max_abs_class_delta_pp": d_int,
            "internal_test_vs_dev_max_abs_plane_delta_pp": max_abs_delta_pp(
                share_table(internal, "plane_code", PLANES), share_table(dev, "plane_code", PLANES)
            ),
            "folds_vs_dev_max_abs_class_delta_pp": fold_delta,
            "min_class_n_internal_test": min(int_cls[c]["n"] for c in CLASSES),
            "min_class_required": min_cls,
            "all_checks_pass": True,
        },
        "clean": {
            "tables": cinfo,
            "share_kept_vs_non_excluded_official": kept,
            "clean_t2_subset_of_clean_t1": True,
            "definitions": {
                "clean_t1": "official-test, not excluded, dup_cluster_t1u contains no official-train image (any official-train image counts, incl. excluded/dropped)",
                "clean_t2": "official-test, not excluded, split_group_all contains no official-train image (same counting)",
            },
        },
        "arithmetic": arith,
        "groups": {
            "split_groups_dev": int(dev["split_group"].nunique()),
            "split_groups_internal_test": int(internal["split_group"].nunique()),
            "split_groups_shared_dev_internal_test": 0,
            "split_groups_shared_between_dev_folds": 0,
        },
    }
    return Splits(meta, internal_df, folds_df, cl1, cl2, info)


# ============================================================================================ edge-level audit (used by the tests and main)
def _edges(meta: pd.DataFrame, cfg: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Positional edge lists from the PAIR FILES (not from group ids): exact, raw NCC >= t, cropped NCC >= t, tier-1 (>= 0.98 raw/crop, or exact)."""
    g = cfg["groups"]
    proc = repo_path(cfg["paths"]["processed_dir"])
    raw, crop = pd.read_parquet(proc / "dup_pairs_t1.parquet"), pd.read_parquet(repo_path(g["pairs_crop_parquet"]))
    for t in (raw, crop):
        assert (meta["basename"].to_numpy()[t["idx_a"]] == t["basename_a"].to_numpy()).all()
    ex = pd.concat([raw[raw["sha_equal"] | raw["pixel_equal"]], crop[crop["sha_equal"] | crop["pixel_equal"]]])[
        ["idx_a", "idx_b"]
    ].drop_duplicates()
    t, t1 = g["split_ncc_threshold"], g["tier1_threshold"]
    pick = lambda d, thr: (lambda s: (s["idx_a"].to_numpy(), s["idx_b"].to_numpy()))(d[d["ncc"] >= thr])  # noqa: E731
    out = {
        "exact": (ex["idx_a"].to_numpy(), ex["idx_b"].to_numpy()),
        "ncc_raw": pick(raw, t),
        "ncc_crop": pick(crop, t),
        "tier1_raw": pick(raw, t1),
        "tier1_crop": pick(crop, t1),
    }
    out["tier1"] = tuple(np.concatenate([out[k][i] for k in ("exact", "tier1_raw", "tier1_crop")]) for i in (0, 1))
    return out


def _tier2_edges(
    meta: pd.DataFrame, cfg: dict, rows_a: np.ndarray, rows_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tier-2 edges (centered cosine >= cfg cosine) between positional row sets A and B (float64, CPU). Returns (i, j, cosine).

    The centering mean is the frozen official-train one (``tier2.centering_index``); nothing is fitted on the rows in A or B.
    """
    from btmri.preprocessing import tier2 as t2

    g = cfg["groups"]["tier2"]
    feats = np.load(repo_path(g["feats_npy"]))
    mean = t2.fit_mean(feats, t2.centering_index(meta))
    e = t2.center_and_normalise(feats, mean).astype(np.float64)
    cos = e[rows_a] @ e[rows_b].T
    ii, jj = np.nonzero(cos >= g["cosine"])
    return rows_a[ii], rows_b[jj], cos[ii, jj]


def edge_audit_modelling(meta: pd.DataFrame, cfg: dict) -> dict:
    """Edges (exact / NCC >= 0.93 raw or cropped / tier-2 centered cosine >= 0.87) that connect two different parts of the modelling set.

    Parts: dev fold 0..4 and internal-test. Excluded and dropped images are not parts (they are bridges only). An edge between two
    members of the same part is fine; the report counts, per edge type, the edges that cross parts: (a) dev <-> internal-test,
    (b) dev fold <-> other dev fold. All must be 0. Computed from the pair files and the tier-2 features, never from ``split_group``.
    """
    part = np.full(len(meta), "", dtype=object)
    r, f = meta["role"].to_numpy(), meta["fold"].to_numpy()
    part[r == "internal_test"] = "internal_test"
    dev = np.flatnonzero(r == "dev")
    part[dev] = [f"dev{int(k)}" for k in f[dev]]
    modelling = np.flatnonzero(part != "")
    edges = _edges(meta, cfg)
    ia, ib, _ = _tier2_edges(meta, cfg, modelling, modelling)
    m = ia < ib
    edges["tier2"] = (ia[m], ib[m])
    out = {}
    for name in ("exact", "ncc_raw", "ncc_crop", "tier2"):
        a, b = edges[name]
        both = (part[a] != "") & (part[b] != "")
        cross = both & (part[a] != part[b])
        dev_int = cross & ((part[a] == "internal_test") ^ (part[b] == "internal_test"))
        out[name] = {
            "edges_inside_modelling_set": int(both.sum()),
            "edges_dev_internal_test": int(dev_int.sum()),
            "edges_between_dev_folds": int((cross & ~dev_int).sum()),
        }
    out["total_violations"] = int(
        sum(v["edges_dev_internal_test"] + v["edges_between_dev_folds"] for v in out.values() if isinstance(v, dict))
    )
    return out


def edge_audit_clean(meta: pd.DataFrame, cfg: dict) -> dict:
    """Edges linking a clean-list image to ANY official-train image (excluded and dropped included, as in the clean-list definition).

    clean-t1: tier-1 edges only (exact, NCC >= 0.98 raw or cropped). clean-t2: every split-grouping edge type (exact, NCC >= 0.93, tier-2 >= 0.87).
    Both counts must be 0.
    """
    tr = (meta["split"] == "train").to_numpy()
    c1, c2 = (meta[c].fillna(False).to_numpy().astype(bool) for c in ("clean_t1", "clean_t2"))
    edges = _edges(meta, cfg)
    hit = lambda a, b, clean: int(((clean[a] & tr[b]) | (clean[b] & tr[a])).sum())  # noqa: E731
    t1 = hit(*edges["tier1"], c1)
    n2 = {k: hit(*edges[k], c2) for k in ("exact", "ncc_raw", "ncc_crop")}
    ia, ib, _ = _tier2_edges(meta, cfg, np.flatnonzero(c2), np.flatnonzero(tr))
    n2["tier2"] = int(len(ia))
    return {
        "clean_t1_edges_to_official_train": t1,
        "clean_t2_edges_to_official_train_by_type": n2,
        "clean_t2_edges_total": int(sum(n2.values())),
    }


# ============================================================================================ writing
def write_lists(s: Splits, out_dir: Path) -> dict[str, str]:
    """Write the four CSVs (sorted by basename, LF line endings -> byte-identical on re-run) and return {file: sha256}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {
        "internal_test.csv": s.internal_test,
        "folds.csv": s.folds,
        "clean_test_t1.csv": s.clean_t1,
        "clean_test_t2.csv": s.clean_t2,
    }
    for n, df in names.items():
        assert df["basename"].is_monotonic_increasing and df["basename"].is_unique
        df.to_csv(out_dir / n, index=False, lineterminator="\n")
    return {n: sha256_file(out_dir / n) for n in names}


# ============================================================================================ guarded loaders (CLAUDE.md L1 / L5)
def _proc(processed_dir: str | Path | None) -> Path:
    return Path(processed_dir) if processed_dir else repo_path(load_config(CONFIG_DEFAULT)["paths"]["processed_dir"])


def _need_final(final: bool, what: str) -> None:
    if not final:
        raise PermissionError(
            f"{what} is a test set: CLAUDE.md L1 (test isolation) and L5 (evaluation gate) allow it only from "
            "`btmri.eval --split ... --final`, which logs the run in docs/03_EXPERIMENTS.md. Pass final=True only there."
        )


def load_folds(processed_dir: str | Path | None = None) -> pd.DataFrame:
    """Dev set with its fold (0-4; fold 0 = selection fold). Never contains internal-test, official-test, excluded or dropped images."""
    df = pd.read_csv(_proc(processed_dir) / "folds.csv")
    assert df["fold"].isin(range(5)).all()
    return df


def load_internal_test(final: bool = False, processed_dir: str | Path | None = None) -> pd.DataFrame:
    """Internal-test list (D-018 headline test). Raises PermissionError unless ``final=True`` (CLAUDE.md L1 test isolation, L5 gate)."""
    _need_final(final, "internal-test")
    return pd.read_csv(_proc(processed_dir) / "internal_test.csv")


def load_clean_test(tier: int, final: bool = False, processed_dir: str | Path | None = None) -> pd.DataFrame:
    """Official clean-t1 (tier=1) or clean-t2 (tier=2) list. Raises PermissionError unless ``final=True`` (CLAUDE.md L1, L5)."""
    if tier not in (1, 2):
        raise ValueError("tier must be 1 or 2")
    _need_final(final, f"clean-t{tier}")
    return pd.read_csv(_proc(processed_dir) / f"clean_test_t{tier}.csv")


def load_official_test(final: bool = False, processed_dir: str | Path | None = None) -> pd.DataFrame:
    """All 1,000 official-test rows as released (``is_excluded`` flags the 10 excluded ones). Raises PermissionError unless ``final=True``."""
    _need_final(final, "official test")
    cols = [
        "basename",
        "class_code",
        "plane_code",
        "split_group_all",
        "dup_cluster_t1u",
        "is_excluded",
        "plane_label_noisy",
        "has_mask",
        "clean_t1",
        "clean_t2",
    ]
    m = pd.read_parquet(_proc(processed_dir) / "metadata.parquet", columns=cols + ["split"])
    return m[m["split"] == "test"][cols].sort_values("basename").reset_index(drop=True)


# ============================================================================================ CLI
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG_DEFAULT)
    cfg = load_config(ap.parse_args().config)
    t0 = time.time()
    meta_path = repo_path(cfg["paths"]["metadata_parquet"])
    meta = pd.read_parquet(meta_path).drop(columns=["role", "fold", "clean_t1", "clean_t2"], errors="ignore")
    try:
        s = build_splits(meta, cfg)
    except SplitCheckError as e:
        print(
            f"===== QUESTION =====\nTASK: P2.4\nBLOCKER: {e}\n(nothing written)\n====================", file=sys.stderr
        )
        return 3
    proc = repo_path(cfg["paths"]["processed_dir"])
    hashes = write_lists(s, proc)
    s.meta.to_parquet(meta_path, index=False)
    edge = {"modelling_set": edge_audit_modelling(s.meta, cfg), "clean_lists": edge_audit_clean(s.meta, cfg)}
    assert (
        edge["modelling_set"]["total_violations"] == 0
        and edge["clean_lists"]["clean_t1_edges_to_official_train"] == 0
        and edge["clean_lists"]["clean_t2_edges_total"] == 0
    ), edge
    metrics = s.info | {
        "edge_level_audit": edge,
        "output_sha256": hashes,
        "guards": {
            "load_folds": "dev only",
            "load_internal_test/load_clean_test/load_official_test": "PermissionError unless final=True (L1, L5)",
            "called_with_final_true_in_P2.4": False,
        },
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_splits.json",
        run_id=RUN_ID,
        phase=2,
        task="SPL",
        cfg=cfg,
        split="dev/internal_test/official_clean",
        metrics=metrics,
        artifacts=[f"data/processed/{n}" for n in hashes]
        + ["data/processed/metadata.parquet", "reports/figures/p2_split_balance.png"],
    )
    ch, b = s.info["internal_test_choice"], s.info["balance"]
    print(
        f"done in {time.time() - t0:.0f}s | internal-test = candidate {ch['chosen_candidate_fold']} (n={len(s.internal_test)}) | max class delta vs dev {b['internal_test_vs_dev_max_abs_class_delta_pp']:.2f} pp "
        f"| folds {max(b['folds_vs_dev_max_abs_class_delta_pp'].values()):.2f} pp | clean-t1 {len(s.clean_t1)} clean-t2 {len(s.clean_t2)} | edge violations 0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
