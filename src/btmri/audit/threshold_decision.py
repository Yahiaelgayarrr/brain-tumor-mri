"""P1.3b: record the locked tier-1 threshold and the evidence around it.
``python -m btmri.audit.threshold_decision`` -> reports/metrics/p1_dup_threshold_decision.json (run P1-AUD-009)
and reports/figures/p1_dup_label_conflicts.png

Why: D-018 changes the headline evaluation because of what this audit found, so the decision, its sensitivity, the
leakage breakdown by class and plane, the clean-t1 PREVIEW (final clean lists are P2), the label conflicts, the cross-plane
pairs and the odd clusters for the outlier review (P1.4) must be saved as numbers, not prose. Read-only: nothing is
removed or fitted; test images are only counted (L1 allows overlap measurement).
Note on the run id: P1-AUD-008 is already used by p1_dup_boundary_pairs.json (commit 2ec981f); ids must be unique.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from btmri.audit.dup_figures import pair_sheet
from btmri.data.labels import CLASS_CODES, PLANE_CODES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-AUD-009"
DECISION = (
    "Tier-1 NCC threshold = 0.98 (allowed 0.97-0.99), decided by the Sub-Director on 2026-11-24 after visual review "
    "of p1_dup_pairs_boundary.png and p1_dup_pairs_reference.png."
)
OTHER_PROPS = [
    "basename",
    "split",
    "class_code",
    "plane_code",
    "pil_mode",
    "width",
    "height",
    "int_mean",
    "int_std",
    "near_black_frac",
    "brain_frac",
]


def pct(n: int, d: int) -> dict:
    return {"n": int(n), "denominator": int(d), "pct": 100.0 * n / d if d else None}


def leak_table(test: pd.DataFrame, col: str, values) -> dict:
    """Per value of ``col``: test images, direct train match (nn rule), cluster contains a train image (D-007 clean-t1 rule),
    and the clean-t1 PREVIEW (= kept by the cluster rule)."""
    out = {}
    for v in values:
        t = test[test[col] == v]
        n = len(t)
        nn_n = int((t["test_has_train_match_t1"] == True).sum())  # noqa: E712
        cl_n = int(t["dup_cluster_t1_has_train"].sum())
        out[v] = {
            "n_total": n,
            "nn_rule_train_match": pct(nn_n, n),
            "cluster_rule_train_in_cluster": pct(cl_n, n),
            "clean_t1_preview_kept": pct(n - cl_n, n),
            "removed_by_cluster_rule": cl_n,
        }
    return out


def chain_explanation(meta: pd.DataFrame, pairs: pd.DataFrame, t: float) -> dict:
    """Why cluster-rule count can exceed nn-rule count: a test image reaches a train image only through other test images."""
    test = meta["split"] == "test"
    extra = meta[test & meta["dup_cluster_t1_has_train"] & (meta["test_has_train_match_t1"] == False)].index  # noqa: E712
    hi = pairs[pairs["ncc"] >= t]
    adj: dict[int, set[int]] = {}
    for a, b in zip(hi["idx_a"], hi["idx_b"]):
        adj.setdefault(int(a), set()).add(int(b))
        adj.setdefault(int(b), set()).add(int(a))
    direct = set(meta.index[test & (meta["test_has_train_match_t1"] == True)])  # noqa: E712
    two_hop = sum(any(j in direct for j in adj.get(int(i), ())) for i in extra)
    has_nb = sum(bool(adj.get(int(i))) for i in extra)
    return {
        "n_test_in_train_cluster_without_direct_train_match": len(extra),
        "all_have_a_pair_partner": has_nb == len(extra),
        "reached_via_one_test_partner_with_direct_match": int(two_hop),
        "reached_via_longer_chain": len(extra) - int(two_hop),
        "explanation": (
            "counts are equal: every test image in a cluster that contains a train image also has a direct train match "
            "(no chain-only cases), so nn rule and cluster rule coincide at 0.98"
            if not len(extra)
            else "cluster = connected component of pairs >= threshold; these test images join a train cluster through other test images; "
            "the nn rule is a subset of the cluster rule"
        ),
    }


def cluster_members(meta: pd.DataFrame, cid: str) -> dict:
    m = meta[meta["dup_cluster_t1"] == cid]
    return {"cluster": cid, "size": len(m), "members": m[OTHER_PROPS].to_dict("records")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    d = cfg["duplicates"]
    t = d["locked_threshold"]
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    pdir = repo_path(cfg["paths"]["processed_dir"])
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    pairs = pd.read_parquet(pdir / "dup_pairs_t1.parquet")
    near = json.loads((mdir / "p1_duplicates_near.json").read_text())["metrics"]
    bnd = json.loads((mdir / "p1_dup_boundary_pairs.json").read_text())["metrics"]
    assert "dup_cluster_t1" in meta, "run btmri.audit.assign_clusters first"
    assert abs(t - near["provisional_threshold"]) < 1e-9

    sens = []
    for r in near["sweep"]:
        if r["threshold"] in (0.97, 0.98, 0.99):
            sens.append(
                {
                    "threshold": r["threshold"],
                    "pairs": r["pairs"],
                    "test_with_train_match": r["test_with_train_match"],
                    "train_in_non_singleton_cluster": r["clusters"]["train_images_in_non_singleton"],
                    "cross_class_pairs": r["cross_class_pairs"],
                    "largest_cluster_size": r["clusters"]["largest_cluster_size"],
                    "largest_cluster_pct_of_train": r["clusters"]["largest_cluster_pct_of_train"],
                }
            )

    test = meta[meta["split"] == "test"]
    classes, planes = list(CLASS_CODES), list(PLANE_CODES)
    per_class, per_plane = leak_table(test, "class_code", classes), leak_table(test, "plane_code", planes)
    overall = leak_table(test.assign(all="all"), "all", ["all"])["all"]
    cp = {}
    for c in classes:
        for p in planes:
            sub = test[(test["class_code"] == c) & (test["plane_code"] == p)]
            cp[f"{c}/{p}"] = {
                "n_total": len(sub),
                "clean_t1_preview_kept": int((~sub["dup_cluster_t1_has_train"]).sum()),
                "removed": int(sub["dup_cluster_t1_has_train"].sum()),
            }
    for tab in (per_class, per_plane):  # self-check: kept + removed = total
        assert all(v["clean_t1_preview_kept"]["n"] + v["removed_by_cluster_rule"] == v["n_total"] for v in tab.values())
    assert sum(v["n_total"] for v in per_class.values()) == len(test) == 1000
    chain = chain_explanation(meta, pairs, t)
    print("nn rule:", overall["nn_rule_train_match"], "| cluster rule:", overall["cluster_rule_train_in_cluster"])
    print("difference explained by chains:", chain)

    hi = pairs[pairs["ncc"] >= t]
    tt = hi[hi["pair_type"] == "train-test"]
    assert not tt["cross_class"].any()
    other = ~tt["transform"].isin(["id", "flipH"])
    tbreak = {
        c: {
            "flipH": int(((tt["class_a"] == c) & (tt["transform"] == "flipH")).sum()),
            "id": int(((tt["class_a"] == c) & (tt["transform"] == "id")).sum()),
            "other": int(((tt["class_a"] == c) & other).sum()),
        }
        for c in classes
    }
    tbreak["all"] = {k: sum(v[k] for v in tbreak.values()) for k in ("flipH", "id", "other")}
    assert sum(tbreak["all"].values()) == len(tt)

    mi = meta.set_index("basename")
    cc = hi[hi["cross_class"]].sort_values("ncc", ascending=False)
    conflicts = [
        {
            "basename_a": r.basename_a,
            "basename_b": r.basename_b,
            "class_a": r.class_a,
            "class_b": r.class_b,
            "ncc": float(r.ncc),
            "transform": r.transform,
            "pair_type": r.pair_type,
            "split_a": r.split_a,
            "split_b": r.split_b,
            "plane_a": r.plane_a,
            "plane_b": r.plane_b,
            "mode_a": mi.at[r.basename_a, "pil_mode"],
            "mode_b": mi.at[r.basename_b, "pil_mode"],
            "size_a": f"{mi.at[r.basename_a, 'width']}x{mi.at[r.basename_a, 'height']}",
            "size_b": f"{mi.at[r.basename_b, 'width']}x{mi.at[r.basename_b, 'height']}",
            "sha_equal": bool(r.sha_equal),
            "pixel_equal": bool(r.pixel_equal),
        }
        for r in cc.itertuples()
    ]
    conflict_images = sorted({c["basename_a"] for c in conflicts} | {c["basename_b"] for c in conflicts})
    assert conflict_images == sorted(pd.read_csv(pdir / "label_conflicts.csv")["basename"]), (
        "label_conflicts.csv must list exactly the conflict images"
    )
    xp = hi[hi["cross_plane"]].sort_values("ncc", ascending=False)
    key = lambda a, b: "-".join(sorted((a, b)))  # noqa: E731
    xp_list = [
        {
            "basename_a": r.basename_a,
            "basename_b": r.basename_b,
            "plane_a": r.plane_a,
            "plane_b": r.plane_b,
            "class_a": r.class_a,
            "class_b": r.class_b,
            "ncc": float(r.ncc),
            "transform": r.transform,
            "pair_type": r.pair_type,
        }
        for r in xp.itertuples()
    ]
    xp_counts = {}
    for r in xp.itertuples():
        xp_counts[key(r.plane_a, r.plane_b)] = xp_counts.get(key(r.plane_a, r.plane_b), 0) + 1

    probes = d["odd_cluster_probes"]
    ids = list(dict.fromkeys(mi.at[b, "dup_cluster_t1"] for b in probes))
    odd = {
        "purpose": "list for the P1.4 outlier review; no conclusions drawn here",
        "probes": probes,
        "clusters": [cluster_members(meta, c) for c in ids],
    }

    # label-conflict figure
    small = np.load(pdir / "dup_gray64_t1.npy")
    rows = [{**r, "label": f"LC{k}", "band": "label conflict"} for k, r in enumerate(cc.to_dict("records"), 1)]
    pair_sheet(
        rows,
        small,
        meta,
        repo_path(cfg["paths"]["raw_dir"]),
        "Label conflicts at NCC ≥ 0.98: the same picture under two labels (me = meningioma, pi = pituitary)",
        repo_path("reports/figures/p1_dup_label_conflicts.png"),
        per_row=1,
        width=11.0,
    )

    metrics = {
        "decision": DECISION,
        "threshold": t,
        "allowed_range": d["locked_range"],
        "reason": " ".join(d["decision_reason"].split()),
        "decided_by": "Sub-Director",
        "decision_date": d["verdicts"]["date"],
        "threshold_status": "locked (was provisional in P1.3); cluster column dup_cluster_t1 = cluster_098",
        "verdict_source": "reports/metrics/p1_dup_boundary_pairs.json",
        "verdict_summary": bnd["verdict_summary"],
        "sensitivity": sens,
        "leakage_at_0.98": {
            "overall": overall,
            "per_class": per_class,
            "per_plane": per_plane,
            "chain_explanation": chain,
            "train_test_pair_transforms_per_class": tbreak,
            "note": "nn rule = nearest TRAIN neighbour NCC >= 0.98; cluster rule (D-007 clean-t1) = the test image's tier-1 cluster contains any train image",
        },
        "clean_t1_preview": {
            "label": "preview - final clean lists are P2",
            "rule": "test image kept iff its tier-1 cluster contains no train image",
            "total_kept": overall["clean_t1_preview_kept"],
            "per_class": {c: v["clean_t1_preview_kept"] for c, v in per_class.items()},
            "per_plane": {p: v["clean_t1_preview_kept"] for p, v in per_plane.items()},
            "per_class_plane": cp,
        },
        "label_conflicts": {
            "path": "data/processed/label_conflicts.csv",
            "basenames": sorted(pd.read_csv(pdir / "label_conflicts.csv")["basename"]),
            "n_rows_in_csv": int(len(pd.read_csv(pdir / "label_conflicts.csv"))),
            "n_pairs": len(conflicts),
            "pairs": conflicts,
            "images": conflict_images,
            "n_images": len(conflict_images),
            "note": "images to be listed in label_conflicts.csv in P2 (D-018); nothing removed here",
        },
        "cross_plane_pairs": {
            "n": len(xp_list),
            "counts_per_plane_combination": xp_counts,
            "counts_per_pair_type": {k: int(v) for k, v in xp["pair_type"].value_counts().items()},
            "pairs": xp_list,
        },
        "flag_for_outlier_review": odd,
        "escalation_E2": {
            "what": "566/1,000 official test images (56.6%) have a train near-duplicate at 0.98; limit 5%",
            "escalated_by": "Sub-Director",
            "escalated_to": "Director",
            "when": "2026-11-24 ~22:40",
            "builder_action": "none (recorded only); nothing removed or changed",
        },
    }
    write_metrics_json(
        mdir / "p1_dup_threshold_decision.json",
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=["reports/figures/p1_dup_label_conflicts.png", "reports/metrics/p1_dup_boundary_pairs.json"],
    )
    print("wrote p1_dup_threshold_decision.json; label conflicts", len(conflicts), "cross-plane", len(xp_list))


if __name__ == "__main__":
    main()
