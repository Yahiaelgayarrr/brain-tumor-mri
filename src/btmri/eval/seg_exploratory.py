"""P4.5: post-hoc exploratory segmentation analyses from saved files (approved in the P4.4 review).

``python -m btmri.eval.seg_exploratory``

Everything here was defined *after* the test scores were known, so it describes results; it is not a test of a hypothesis and it
changes no choice. No model is loaded: inputs are the saved per-image predictions, metadata and the saved duplicate-audit files.

a. class-standardized comparison: each set's per-class mean Dice re-weighted to the internal-test class mix, which separates
   "the set has more of the hard class" (class mix) from "the same class scores lower" (within class);
b. official Dice by where the image's tier-1 train partner sits (P3 groups a-e);
c. internal-test images whose ``split_group_all`` group also holds a training image: how they are linked, and their Dice;
d. (P4.6) per-class Dice inside partner groups a, b, c, e, and each group re-weighted to group e's class mix.
"""

from __future__ import annotations

import argparse
import json
from collections import deque

import numpy as np
import pandas as pd

from btmri.eval import final_report as p3
from btmri.eval import pipeline, seg_final
from btmri.eval.bootstrap import cluster_bootstrap, cluster_bootstrap_difference
from btmri.eval.seg_metrics import TUMOR_CLASSES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import METRICS

REP_ID = "P4-REP-016"
STATUS = "post-hoc exploratory"
SETS = seg_final.SETS
N_BOOT, SEED = 1000, 42
CLUSTERS = {
    "internal_test": "split_group",
    "official": "split_group_all",
    "clean_t1": "split_group_all",
    "clean_t2": "split_group_all",
}
PREFIX = "pp_"  # primary row: min_area 42


# ------------------------------------------------------------------ a. class standardization
def class_means(d: pd.DataFrame, metric: str) -> tuple[dict[str, float], dict[str, int]]:
    g = d.groupby("class_code")[metric]
    means, counts = g.mean(), g.size()
    return {c: float(means.get(c, np.nan)) for c in TUMOR_CLASSES}, {c: int(counts.get(c, 0)) for c in TUMOR_CLASSES}


def standardize(means: dict[str, float], weights: dict[str, float]) -> float:
    """Mean the set would have if its classes appeared in the shares ``weights`` (direct standardization)."""
    return float(sum(weights[c] * means[c] for c in weights))


def decompose(set_df: pd.DataFrame, ref_df: pd.DataFrame, metric: str) -> dict:
    """Gap (set minus reference) = within-class part + class-mix part; both orders of the split, because it is not unique."""
    m_set, n_set = class_means(set_df, metric)
    m_ref, n_ref = class_means(ref_df, metric)
    w_set = {c: n_set[c] / sum(n_set.values()) for c in TUMOR_CLASSES}
    w_ref = {c: n_ref[c] / sum(n_ref.values()) for c in TUMOR_CLASSES}
    observed, reference = float(set_df[metric].mean()), float(ref_df[metric].mean())
    gap = observed - reference
    at_ref_mix = standardize(m_set, w_ref)
    ref_at_set_mix = standardize(m_ref, w_set)

    def parts(within: float, mix: float) -> dict:
        return {"within_class": within, "class_mix": mix, "class_mix_share_of_gap": mix / gap if gap else float("nan")}

    return {
        "n_per_class": n_set,
        "class_share": w_set,
        "per_class_mean": m_set,
        "observed_mean": observed,
        "standardized_to_internal_mix": at_ref_mix,
        "gap_vs_internal": gap,
        "decomposition": parts(at_ref_mix - reference, observed - at_ref_mix),
        "decomposition_other_order": parts(observed - ref_at_set_mix, ref_at_set_mix - reference),
    }


def class_standardized(frames: dict[str, pd.DataFrame], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    ref = frames["internal_test"]
    out = {
        "status": STATUS,
        "row": "primary (min_area 42), tumor images",
        "reference_mix": "internal_test",
        "definitions": {
            "standardized_to_internal_mix": "sum over classes of (set's per-class mean x internal-test class share)",
            "within_class": "standardized_to_internal_mix minus internal-test mean",
            "class_mix": "set's observed mean minus its standardized mean",
            "decomposition_other_order": "within = set minus internal means re-weighted to the set's mix; mix = the rest",
        },
        "sets": {},
    }
    for name, d in frames.items():
        rec = {"n": int(len(d)), "cluster_col": CLUSTERS[name]}
        for metric, col in (("dice", PREFIX + "dice"), ("iou", PREFIX + "iou")):
            rec[metric] = decompose(d, ref, col)
            n_ref = ref["class_code"].value_counts()
            w = {c: n_ref[c] / len(ref) for c in TUMOR_CLASSES}

            def fn(x: pd.DataFrame, col=col, w=w) -> dict[str, float]:
                means, _ = class_means(x, col)
                return {
                    **{f"mean_{c}": means[c] for c in TUMOR_CLASSES},
                    "observed": float(x[col].mean()),
                    "standardized": standardize(means, w),
                }

            rec[metric]["ci95"] = cluster_bootstrap(fn, d, CLUSTERS[name], n_boot, seed)
        out["sets"][name] = rec
    return out


# ------------------------------------------------------------------ b. official by partner location
def partner_location(official: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    places = p3.partner_locations(p3.leakage_reference())[0]
    out = seg_final.partner_split(official, places, n_boot, seed)
    p3_groups = json.loads((METRICS / "p3_eval_official.json").read_text())["metrics"]["leakage_by_partner_location"][
        "groups"
    ]
    for g, rec in out["groups"].items():
        if rec["n"] != p3_groups[g]["n"]:
            raise RuntimeError(f"group {g}: {rec['n']} images here, {p3_groups[g]['n']} in P3 §3.11")
    return {
        **out,
        "status": STATUS,
        "row_label": p3.official_label(p3.leakage_reference()),
        "note": "recommended in PHASE_3_REPORT §9; P4.4's trigger (positive official-minus-internal gap) did not fire; "
        "group assignment is the P3 code (final_report.partner_locations); group sizes equal P3's",
    }


# ------------------------------------------------------------------ d. per class inside the partner groups (P4.6)
PARTNER_BY_CLASS_GROUPS = ("in_model_training_rows", "else_in_fold0_val", "else_in_internal_test", p3.NO_PARTNER)


def partner_by_class_table(official: pd.DataFrame, places: pd.Series, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Because the groups differ in class mix, show each class separately and every group at one common mix (group e's).

    The weights are group e's observed class shares and are held fixed while resampling.
    """
    where = places.reindex(official["image_id"]).fillna(p3.NO_PARTNER).to_numpy()
    tumor = {g: official[(where == g) & official["is_tumor"].to_numpy()] for g in PARTNER_BY_CLASS_GROUPS}
    _, n_ref = class_means(tumor[p3.NO_PARTNER], PREFIX + "dice")
    weights = {c: n_ref[c] / sum(n_ref.values()) for c in TUMOR_CLASSES}
    groups = {}
    for g, t in tumor.items():
        per_class = {}
        for c in TUMOR_CLASSES:
            sub = t[t["class_code"] == c]
            per_class[c] = {
                "n": int(len(sub)),
                "n_clusters": int(sub["split_group_all"].nunique()),
                "mean_dice": cluster_bootstrap(
                    lambda d: {"mean_dice": float(d[PREFIX + "dice"].mean())}, sub, "split_group_all", n_boot, seed
                )["mean_dice"],
            }

        def fn(d: pd.DataFrame) -> dict[str, float]:
            return {
                "observed": float(d[PREFIX + "dice"].mean()),
                "at_group_e_mix": standardize(class_means(d, PREFIX + "dice")[0], weights),
            }

        ci = cluster_bootstrap(fn, t, "split_group_all", n_boot, seed)
        groups[g] = {
            "label": p3.PARTNER_GROUPS[g],
            "n_tumor": int(len(t)),
            "per_class": per_class,
            "mean_dice": ci["observed"],
            "mean_dice_at_group_e_mix": ci["at_group_e_mix"],
        }
    return {
        "status": STATUS,
        "descriptive_only": True,
        "row": "primary (min_area 42), official tumor images",
        "cluster_col": "split_group_all",
        "reference_mix": {"group": p3.NO_PARTNER, "n_per_class": n_ref, "share": weights},
        "groups": groups,
    }


def partner_by_class(official: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    ref = p3.leakage_reference()
    return {
        **partner_by_class_table(official, p3.partner_locations(ref)[0], n_boot, seed),
        "row_label": p3.official_label(ref),
    }


# ------------------------------------------------------------------ c. internal-test images linked to training through split_group_all
def shortest_path(adj: dict[int, set[int]], start: int, targets: set[int]) -> list[int] | None:
    """Breadth-first search; neighbours are visited in index order so the path is deterministic."""
    previous = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node in targets and node != start:
            path = []
            while node is not None:
                path.append(node)
                node = previous[node]
            return path[::-1]
        for nxt in sorted(adj.get(node, ())):
            if nxt not in previous:
                previous[nxt] = node
                queue.append(nxt)
    return None


def adjacency(
    edges: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[int, set[int]], dict[tuple[int, int], list[str]]]:
    adj: dict[int, set[int]] = {}
    kinds: dict[tuple[int, int], list[str]] = {}
    for kind, (ia, ib) in edges.items():
        for a, b in zip(ia.tolist(), ib.tolist()):
            if a == b:
                continue
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
            found = kinds.setdefault((min(a, b), max(a, b)), [])
            if kind not in found:
                found.append(kind)
    return adj, kinds


def split_group_all_graph() -> tuple[pd.DataFrame, dict, dict]:
    """Rebuild the all-6,000 graph with the P2.3c code and saved features; stop if it does not give the stored groups."""
    from btmri.preprocessing import split_groups as sg

    cfg = load_config(repo_path("configs/splits.yaml"))
    g = cfg["groups"]
    ctx = sg.build_ctx(cfg)
    feats = np.load(repo_path(g["tier2"]["feats_npy"]))
    ncc = ctx.pairs[sg.edge_mask(ctx.pairs, g["split_ncc_threshold"])]
    tier1 = ctx.pairs[sg.edge_mask(ctx.pairs, g["tier1_threshold"])]
    edges = {
        "exact": (ctx.exact[:, 0], ctx.exact[:, 1]),
        f"ncc>={g['tier1_threshold']} (tier-1)": (tier1["idx_a"].to_numpy(), tier1["idx_b"].to_numpy()),
        f"ncc>={g['split_ncc_threshold']}": (ncc["idx_a"].to_numpy(), ncc["idx_b"].to_numpy()),
        f"embedding cosine>={g['tier2']['cosine']} (tier-2)": sg.tier2_edges_all(ctx, feats, g["tier2"]["cosine"]),
    }
    ia = np.concatenate([e[0] for e in edges.values()])
    ib = np.concatenate([e[1] for e in edges.values()])
    ids = sg.canonical_ids(sg.components(len(ctx.meta), ia, ib), np.ones(len(ctx.meta), bool), ctx.sortkey)
    if not (ids == ctx.meta["split_group_all"].to_numpy()).all():
        raise RuntimeError("rebuilt graph does not reproduce the stored split_group_all")
    meta = ctx.meta[["basename", "role", "fold", "split_group", "split_group_all", "class_code"]].reset_index(drop=True)
    return (
        meta,
        edges,
        {
            "split_ncc_threshold": g["split_ncc_threshold"],
            "tier1_threshold": g["tier1_threshold"],
            "tier2_cosine": g["tier2"]["cosine"],
            "reproduces_stored_split_group_all": True,
        },
    )


def link_evidence(meta: pd.DataFrame, adj: dict, kinds: dict, node: int, targets: set[int]) -> dict:
    """How one internal-test image reaches the target (dev) images, and whether that is possible without an official-test image."""
    official = set(meta.index[meta["role"] == "official_test"])
    path = shortest_path(adj, node, targets)
    without = shortest_path({a: b - official for a, b in adj.items() if a not in official}, node, targets)

    def step(i: int) -> dict:
        r = meta.iloc[i]
        return {
            "image_id": r["basename"],
            "role": str(r["role"]),
            "fold": None if pd.isna(r["fold"]) else int(r["fold"]),
        }

    return {
        "n_direct_edges_to_target": len(adj.get(node, set()) & targets),
        "reachable_without_official_test_images": without is not None,
        "path": [step(i) for i in path],
        "edge_types": [kinds[(min(a, b), max(a, b))] for a, b in zip(path, path[1:])],
        "official_test_images_on_path": [meta.at[i, "basename"] for i in path if i in official],
    }


def _dice_comparison(df: pd.DataFrame, linked: set[str], n_boot: int, seed: int) -> dict:
    """Linked vs other internal-test tumor images, U-Net alone (primary row). Descriptive."""
    tumor = df[df["is_tumor"]]
    inside = tumor["image_id"].isin(linked)
    a, b = tumor[inside], tumor[~inside]

    def fn(d: pd.DataFrame) -> dict[str, float]:
        return {"mean_dice": float(d[PREFIX + "dice"].mean()), "median_dice": float(d[PREFIX + "dice"].median())}

    def side(d):
        return {
            "n": int(len(d)),
            "n_clusters": int(d["split_group"].nunique()),
            "n_per_class": {c: int((d["class_code"] == c).sum()) for c in TUMOR_CLASSES},
            **cluster_bootstrap(fn, d, "split_group", n_boot, seed),
        }

    std = {
        name: standardize(
            class_means(d, PREFIX + "dice")[0],
            {c: float((a["class_code"] == c).mean()) for c in TUMOR_CLASSES if (a["class_code"] == c).any()},
        )
        for name, d in (("linked", a), ("other_at_linked_mix", b))
    }
    return {
        "linked": side(a),
        "other": side(b),
        "difference_linked_minus_other": cluster_bootstrap_difference(
            fn, a, "split_group", b, "split_group", n_boot, seed
        ),
        "at_linked_class_mix": {**std, "difference": std["linked"] - std["other_at_linked_mix"]},
    }


def linked_internal(internal: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    meta, edges, graph = split_group_all_graph()
    adj, kinds = adjacency(edges)
    dev = meta["role"] == "dev"
    targets = {"trained_on": set(meta.index[dev & (meta["fold"] != 0).fillna(False)]), "any_dev": set(meta.index[dev])}
    inside = meta["role"] == "internal_test"
    sets = {}
    for name, nodes in targets.items():
        groups = set(meta.loc[list(nodes), "split_group_all"])
        linked = meta[inside & meta["split_group_all"].isin(groups)]
        if linked["split_group"].isin(set(meta.loc[list(nodes), "split_group"])).any():
            raise RuntimeError(f"{name}: a linked image shares split_group with a dev image")
        evidence = []
        for i, r in linked.sort_values("basename").iterrows():
            members = meta[meta["split_group_all"] == r["split_group_all"]]
            evidence.append(
                {
                    "image_id": r["basename"],
                    "class": r["class_code"],
                    "split_group": r["split_group"],
                    "split_group_all": r["split_group_all"],
                    "group_roles": {str(k): int(v) for k, v in members["role"].value_counts().sort_index().items()},
                    **link_evidence(meta, adj, kinds, int(i), nodes),
                }
            )
        names = set(linked["basename"])
        seg = internal[internal["image_id"].isin(names)]
        if len(seg) != len(names):
            raise RuntimeError("linked images missing from the segmentation predictions")
        sets[name] = {
            "n": len(names),
            "n_tumor": int(seg["is_tumor"].sum()),
            "n_groups": int(linked["split_group_all"].nunique()),
            "n_with_direct_edge_to_target": sum(e["n_direct_edges_to_target"] > 0 for e in evidence),
            "n_reachable_without_official_test": sum(e["reachable_without_official_test_images"] for e in evidence),
            "n_with_official_test_on_shortest_path": sum(bool(e["official_test_images_on_path"]) for e in evidence),
            "official_test_images_on_paths": sorted({n for e in evidence for n in e["official_test_images_on_path"]}),
            "dice_tumor_unet_primary": _dice_comparison(internal, names, n_boot, seed),
            "images": evidence,
        }
    sets["trained_on"]["label"] = (
        "primary: group holds an image the U-Net was trained on (dev folds != 0), as in P4.4's leakage check"
    )
    sets["any_dev"]["label"] = (
        "second row: group holds any dev image (folds 0-4; fold 0 was validation, never trained on)"
    )
    return {
        "status": STATUS,
        "descriptive_only": True,
        "graph": graph,
        "limitation": "D-018 isolates the internal-test by split_group (official train only); split_group_all also links images "
        "through official-test images, so some residual relatedness to dev images remains",
        "sets": sets,
    }


# ------------------------------------------------------------------ build
def build(n_boot: int = N_BOOT) -> dict:
    paths = seg_final.Paths()
    preds = {s: seg_final.predictions(paths, s) for s in SETS}
    tumor = {s: d[d["is_tumor"]] for s, d in preds.items()}
    summary = json.loads((METRICS / "p4_seg_metrics.json").read_text())["metrics"]["sets"]
    for s, d in tumor.items():
        if abs(d[PREFIX + "dice"].mean() - summary[s]["rows"]["primary"]["dice"]["mean"]) > 1e-12:
            raise RuntimeError(f"{s}: mean Dice differs from p4_seg_metrics.json")
    return {
        "status": STATUS,
        "note": "defined after the test scores were known; changes no choice; no model inference",
        "model_run_id": seg_final.RUN,
        "bootstrap": {"n_resamples": n_boot, "seed": SEED, "level": 0.95},
        "class_standardized": class_standardized(tumor, n_boot),
        "official_partner_location": partner_location(preds["official"], n_boot),
        "partner_by_class": partner_by_class(preds["official"], n_boot),
        "internal_linked_through_split_group_all": linked_internal(preds["internal_test"], n_boot),
    }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    metrics = build()
    cfg = json.loads((METRICS / f"{seg_final.RUN}_internal_test_seg.json").read_text())["config"]
    out = METRICS / "p4_seg_exploratory.json"
    inputs = [pipeline._rel(pipeline.PREDICTIONS / f"{seg_final.RUN}_{s}_seg.parquet") for s in SETS]
    write_metrics_json(
        out,
        run_id=REP_ID,
        phase=4,
        task="REP",
        cfg={**cfg, "report": "seg_exploratory"},
        metrics=metrics,
        artifacts=[
            pipeline._rel(out),
            *inputs,
            "data/processed/metadata.parquet",
            "data/processed/dup_pairs_t1.parquet",
            "data/processed/dup_pairs_crop.parquet",
        ],
        split="internal_test, official, clean_t1, clean_t2",
    )
    print("->", pipeline._rel(out))


if __name__ == "__main__":
    main()
