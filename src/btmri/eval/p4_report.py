"""P4.6: build the Phase 4 documents from templates, so that no measurement in them is typed by hand.

``python -m btmri.eval.p4_report``         write ``p4_report_facts.json`` and render the documents
``python -m btmri.eval.p4_report --docs``  render the documents only (facts JSON unchanged)

Placeholders are the P3.7 ones (``{{<json stem>:<key>/<key>|<format>}}``, ``{{table:<name>}}``), with a few extra formats for
percentage points and the x100 mIoU scale. No model is loaded and no image is opened; the model files are only hashed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from typing import Any, Callable

from btmri.eval import final_report as F
from btmri.eval.phase_report import (
    GITHUB_LIMIT_BYTES,
    L8_LIMIT,
    PLACEHOLDER,
    TEMPLATES,
    lookup,
    merged,
    metrics,
    path_of,
    table,
)
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import DOCS, METRICS, REPO_ROOT

FACTS_NAME, FACTS_ID = "p4_report_facts.json", "P4-REP-017"
RUN = "P4-SEG-005"
BUNDLE_FILES = ("best.pt", "config.yaml", "postprocess.json", "metrics.json")
NEAR_LIMIT_SHARE = 0.9
SETS = ("internal_test", "official", "clean_t1", "clean_t2")
ROWS = (("primary", "min_area 42 (primary)"), ("min_area_0", "min_area 0"))
REPORT = DOCS / "phases" / "PHASE_4_REPORT.md"
TARGETS = (
    (TEMPLATES / "PHASE_4_REPORT.md.tmpl", REPORT, None),
    (TEMPLATES / "DEFENSE_P4.md.tmpl", DOCS / "DEFENSE.md", "p4-defense"),
    (TEMPLATES / "PHASE_4_LOG_P46.md.tmpl", DOCS / "phases" / "PHASE_4_LOG.md", "p4-6"),
)
CLASS = {"gl": "glioma", "me": "meningioma", "pi": "pituitary"}
PLANE = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
TERTILE = {"small": "small", "medium": "medium", "large": "large"}


def ci(rec: dict, signed: bool = False) -> str:
    return F.ci(rec, signed)


def ci2(rec: dict) -> str:
    """Two-decimal interval for the x100 mIoU scale."""
    return f"{rec['point']:.2f} [{rec['lo']:.2f}, {rec['hi']:.2f}]"


FORMATS: dict[str, Callable[[Any], str]] = {
    "": lambda v: f"{v:.4f}" if isinstance(v, float) else str(v),
    "ci": ci,
    "sci": lambda v: ci(v, signed=True),
    "ci2": ci2,
    "signed": lambda v: f"{v:+.4f}",
    "int": lambda v: f"{int(v):,}",
    "pct1": lambda v: f"{100 * v:.1f}%",
    "pct0": lambda v: f"{100 * v:.0f}%",
    "pp1": lambda v: f"{100 * v:.1f}",
    "spp1": lambda v: f"{100 * v:+.1f}",
    "d1": lambda v: f"{v:.1f}",
    "d2": lambda v: f"{v:.2f}",
    "d3": lambda v: f"{v:.3f}",
}


def resolve(expr: str) -> str:
    source, _, fmt = expr.strip().partition("|")
    stem, _, path = source.partition(":")
    if stem == "table":
        return "\n".join(TABLES[path]())
    return FORMATS[fmt](lookup(stem, path))


def render(template: str) -> str:
    return PLACEHOLDER.sub(lambda m: resolve(m.group(1)), template)


# ------------------------------------------------------------------ facts that no earlier JSON holds
def bundle_files() -> list[dict]:
    out = []
    for name in BUNDLE_FILES:
        p = REPO_ROOT / "models" / RUN / name
        size = p.stat().st_size
        out.append(
            {
                "file": str(p.relative_to(REPO_ROOT)),
                "bytes": size,
                "mb": size / 1e6,
                "mib": size / 2**20,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "over_github_limit": size > GITHUB_LIMIT_BYTES,
                "near_github_limit": size > NEAR_LIMIT_SHARE * GITHUB_LIMIT_BYTES,
            }
        )
    return out


def val_binary_ge_limit() -> list[dict]:
    """P4 validation evaluations whose mask-derived tumor / no-tumor accuracy reaches the L8 limit (smoke and rehearsal left out)."""
    out = []
    for number in range(3, 13):
        path = METRICS / f"P4-SEG-{number:03d}_val_seg.json"
        m = json.loads(path.read_text())["metrics"]
        for row, label in (("raw", "min_area 0"), ("post_processed", "post-processed")):
            block = m.get(row)
            if not block or (row == "post_processed" and m["min_area"] == 0):
                continue
            n, empty = m["n"], block["tumor"]["overall"]["n_empty_prediction"]
            fp = block["no_tumor"]["overall"]["n_fp"]
            accuracy = (n - empty - fp) / n
            if accuracy >= L8_LIMIT:
                out.append(
                    {
                        "run_id": f"P4-SEG-{number:03d}",
                        "row": label,
                        "n": n,
                        "tumor_empty": empty,
                        "no_tumor_fp": fp,
                        "accuracy": accuracy,
                        "json": str(path.relative_to(REPO_ROOT)),
                    }
                )
    # the chosen min_area was applied to the val masks after that run's JSON was written
    chosen = metrics("p4_postprocess")["at_chosen"]
    n = chosen["n_tumor"] + chosen["n_no_tumor"]
    accuracy = (n - chosen["n_tumor_empty"] - chosen["n_fp"]) / n
    if accuracy >= L8_LIMIT:
        out.append(
            {
                "run_id": RUN,
                "row": f"min_area {chosen['min_area']}",
                "n": n,
                "tumor_empty": chosen["n_tumor_empty"],
                "no_tumor_fp": chosen["n_fp"],
                "accuracy": accuracy,
                "json": "reports/metrics/p4_postprocess.json",
            }
        )
    return out


def lost_by_class() -> dict:
    counts = Counter(r["class"] for r in metrics("p4_pipeline_metrics")["lost_tumor_images"]["images"])
    return {c: counts.get(c, 0) for c in CLASS}


def git_state() -> list[dict]:
    """The git_dirty flag of every Phase 4 run and report JSON, as recorded when it was written."""
    out = []
    for path in sorted([*METRICS.glob("p4_*.json"), *METRICS.glob("P4-*.json")]):
        if path.name == FACTS_NAME:
            continue
        d = json.loads(path.read_text())
        out.append({"file": path.name, "run_id": d["run_id"], "git_hash": d["git_hash"], "git_dirty": d["git_dirty"]})
    return out


def facts() -> dict:
    bundle = bundle_files()
    sha = metrics("p4_seg_metrics")["model"]["sha256"]
    for f in bundle:
        key = {"best.pt": "best_pt_sha256", "postprocess.json": "postprocess_json_sha256"}.get(
            f["file"].rsplit("/", 1)[1]
        )
        if key and f["sha256"] != sha[key]:
            raise ValueError(f"{f['file']} is not the file that was evaluated")
    sets = metrics("p4_seg_metrics")["sets"]
    lost = {
        s: sets[s]["rows"]["primary"]["n_empty_prediction_tumor"]
        - sets[s]["rows"]["min_area_0"]["n_empty_prediction_tumor"]
        for s in SETS
    }
    removed = {
        s: sets[s]["rows"]["min_area_0"]["no_tumor"]["n_fp"] - sets[s]["rows"]["primary"]["no_tumor"]["n_fp"]
        for s in SETS
    }
    log = (DOCS / "03_EXPERIMENTS.md").read_text(encoding="utf-8").split("## Test-set evaluation log")[1]
    val = val_binary_ge_limit()
    state = git_state()
    return {
        "bundle": bundle,
        "bundle_by_name": {f["file"].rsplit("/", 1)[1].replace(".", "_"): f for f in bundle},
        "min_area_tumor_predictions_emptied": lost,
        "min_area_false_masks_removed": removed,
        "min_area_false_masks_removed_total": sum(removed.values()),
        "val_derived_binary_ge_99": val,
        "n_val_derived_binary_ge_99": len(val),
        "lost_tumor_by_class": lost_by_class(),
        "p4_test_log_rows": sum(ln.startswith("|") and f"| {RUN} |" in ln for ln in log.split("\n")),
        "json_git_state": state,
    }


# ------------------------------------------------------------------ tables
def set_label(s: str) -> str:
    return metrics("p4_seg_metrics")["sets"][s]["set_label"]


def official_label() -> str:
    return set_label("official")


def t_loss() -> list[str]:
    runs = {**metrics("p4_loss_ablation")["runs"], **metrics("p4_trainset_comparison")["runs"]}
    rows = [
        [
            run,
            r["loss"],
            r["train_set"],
            f"{r['best_epoch']} / {r['stop_epoch']}",
            ci(r["val_mean_dice_ci95"]),
            ci(r["val_mean_iou_ci95"]),
            f"{r['no_tumor']['n_fp']}/{r['no_tumor']['n']}",
        ]
        for run, r in sorted(runs.items())
        if run in metrics("p4_loss_ablation")["runs"]
    ]
    return table(
        ["run ID", "loss", "train set", "best / stop epoch", "val mean Dice", "val mean IoU", "val no-tumor FP"],
        rows,
        path_of("p4_loss_ablation"),
    )


def t_trainset() -> list[str]:
    runs = metrics("p4_trainset_comparison")["runs"]
    rows = [
        [
            run,
            r["train_set"],
            f"{r['n_train_tumor']:,} / {r['n_train_no_tumor']:,}",
            f"{r['best_epoch']} / {r['stop_epoch']}",
            ci(r["val_mean_dice_ci95"]),
            f"{r['no_tumor']['n_fp']}/{r['no_tumor']['n']}",
            f"{r['no_tumor']['mean_false_area_px_all']:.1f}",
        ]
        for run, r in sorted(runs.items())
    ]
    return table(
        [
            "run ID",
            "train set",
            "train tumor / no-tumor",
            "best / stop epoch",
            "val mean Dice",
            "val no-tumor FP",
            "false area px (all no-tumor)",
        ],
        rows,
        path_of("p4_trainset_comparison"),
    )


def t_seeds() -> list[str]:
    m = metrics("p4_seed_variance")
    rows = []
    for cfg in m["configs"].values():
        cells = []
        for seed in m["seeds"]:
            r = cfg["runs_by_seed"][str(seed)]
            cells.append(f"{r['val_mean_dice']:.4f}, FP {r['n_fp']}/{r['n_no_tumor']} ({r['run_id']})")
        d, fp = cfg["val_mean_dice"], cfg["n_fp"]
        rows.append(
            [
                cfg["label"],
                *cells,
                f"Dice {d['mean']:.4f} ± {d['std_ddof1']:.4f}; FP {fp['mean']:.1f} ± {fp['std_ddof1']:.1f}",
            ]
        )
    return table(["config", *[f"seed {s}" for s in m["seeds"]], "mean ± std"], rows, path_of("p4_seed_variance"))


def t_seed_rules() -> list[str]:
    m = metrics("p4_seed_variance")
    rows = []
    for name, c in m["comparisons"].items():
        if not isinstance(c, dict):
            continue
        s = c["difference_summary"]
        rows.append(
            [
                name,
                *[
                    f"{c['per_seed'][str(k)]['difference']:+.4f} → {c['per_seed'][str(k)]['rule_outcome']}"
                    for k in m["seeds"]
                ],
                f"{s['mean']:+.4f} ± {s['std_ddof1']:.4f}",
                "yes" if c["same_outcome_at_every_seed"] else "no",
            ]
        )
    return table(
        ["comparison", *[f"seed {s}" for s in m["seeds"]], "mean ± std", "same outcome at every seed"],
        rows,
        path_of("p4_seed_variance"),
    )


def t_min_area() -> list[str]:
    m = metrics("p4_postprocess")
    rows = [
        [
            str(r["min_area"]),
            f"{r['mean_dice']:.4f}",
            f"{r['mean_iou']:.4f}",
            str(r["n_tumor_empty"]),
            f"{r['n_fp']}/{r['n_no_tumor']}",
            f"{r['mean_false_area_px_all']:.2f}",
        ]
        for r in (m["at_min_area_0"], m["at_chosen"])
    ]
    return table(
        [
            "min_area",
            "val mean Dice",
            "val mean IoU",
            "tumor images with empty prediction",
            "no-tumor FP",
            "false area px",
        ],
        rows,
        path_of("p4_postprocess"),
    )


def t_gap() -> list[str]:
    rows = []
    for run, r in metrics("p4_train_val_gap")["runs"].items():
        tr, va, gap = r["train"], r["val"], r["gap_mean_dice_per_class"]
        rows.append(
            [
                run,
                f"{tr['mean_dice']:.4f}",
                f"{va['mean_dice']:.4f}",
                f"{r['gap_mean_dice']:+.4f}",
                *[
                    f"{tr['mean_dice_per_class'][c]:.4f} / {va['mean_dice_per_class'][c]:.4f} / {gap[c]:+.4f}"
                    for c in CLASS
                ],
                f"{tr['n_fp']}/{tr['n_no_tumor']} ({'seen' if r['train_no_tumor_images_seen_in_training'] else 'unseen'})",
                f"{va['n_fp']}/{va['n_no_tumor']}",
            ]
        )
    return table(
        [
            "run ID",
            "train Dice",
            "val Dice",
            "gap",
            *[f"{n}: train / val / gap" for n in CLASS.values()],
            "train no-tumor FP",
            "val no-tumor FP",
        ],
        rows,
        path_of("p4_train_val_gap"),
    )


def t_sets() -> list[str]:
    rows = []
    for s in SETS:
        for row, name in ROWS:
            r = metrics("p4_seg_metrics")["sets"][s]["rows"][row]
            c, nt, w = r["ci95"], r["no_tumor"], r["weighted_miou_x100"]
            rows.append(
                [
                    set_label(s),
                    name,
                    f"{r['n_tumor']} / {r['n_no_tumor']}",
                    ci(c["mean_dice"]),
                    ci(c["median_dice"]),
                    ci(c["mean_iou"]),
                    f"{nt['n_fp']}/{nt['n']}",
                    ci2(w["per_image"]),
                    ci2(w["pooled_pixel"]),
                ]
            )
    return table(
        [
            "set",
            "row",
            "n tumor / no-tumor",
            "mean Dice",
            "median Dice",
            "mean IoU",
            "no-tumor FP",
            "weighted mIoU per-image",
            "weighted mIoU pooled",
        ],
        rows,
        path_of("p4_seg_metrics"),
    )


def t_spread() -> list[str]:
    rows = []
    for s in SETS:
        for row, name in ROWS:
            r = metrics("p4_seg_metrics")["sets"][s]["rows"][row]
            d, i = r["dice"], r["iou"]
            rows.append(
                [
                    set_label(s),
                    name,
                    f"{d['q25']:.4f} to {d['q75']:.4f}",
                    f"{i['median']:.4f} ({i['q25']:.4f} to {i['q75']:.4f})",
                    str(r["n_empty_prediction_tumor"]),
                    f"{r['distance_to_annotation_ceiling']:.4f}",
                ]
            )
    return table(
        [
            "set",
            "row",
            "Dice quartiles",
            "IoU median (quartiles)",
            "empty predictions on tumor images",
            "annotation ceiling − mean Dice",
        ],
        rows,
        path_of("p4_seg_metrics"),
    )


def _breakdown(key: str, names: dict[str, str]) -> list[str]:
    rows = []
    for s in SETS:
        for row, name in ROWS:
            block = metrics(f"p4_seg_eval_{s}")["rows"][row]["ci95"]["tumor"][key]
            rows.append(
                [
                    set_label(s),
                    name,
                    *[
                        f"{ci(block[k]['mean_dice'])}; IoU {block[k]['mean_iou']['point']:.4f} (n={block[k]['n']})"
                        for k in names
                    ],
                ]
            )
    return table(
        ["set", "row", *[f"{v}: mean Dice [CI]; IoU (n)" for v in names.values()]],
        rows,
        path_of(*[f"p4_seg_eval_{s}" for s in SETS]),
    )


def t_per_class() -> list[str]:
    return _breakdown("per_class", CLASS)


def t_per_plane() -> list[str]:
    return _breakdown("per_plane", PLANE)


def t_per_tertile() -> list[str]:
    return _breakdown("per_size_tertile", TERTILE)


def t_no_tumor() -> list[str]:
    rows = []
    for s in SETS:
        for row, name in ROWS:
            r = metrics("p4_seg_metrics")["sets"][s]["rows"][row]
            nt = r["no_tumor"]
            only = nt["mean_false_area_px_fp_only"]
            rows.append(
                [
                    set_label(s),
                    name,
                    f"{nt['n_fp']}/{nt['n']}",
                    ci(r["ci95"]["fp_rate"]),
                    f"{nt['mean_false_area_px_all']:.2f} ({nt['mean_false_area_pct_brain_all']:.4f}%)",
                    "— (no false mask)"
                    if only is None
                    else f"{only:.1f} ({nt['mean_false_area_pct_brain_fp_only']:.3f}%)",
                ]
            )
    return table(
        [
            "set",
            "row",
            "images with a false mask",
            "rate [CI]",
            "false area px (% brain), all no-tumor",
            "false area px (% brain), false-mask images",
        ],
        rows,
        path_of("p4_seg_metrics"),
    )


def t_brisc() -> list[str]:
    m = metrics("p4_brisc_comparison")
    rows = []
    for s in SETS:
        r = m["sets"][s]["primary"]
        w = r["weights"]
        rows.append([set_label(s), ci2(r["per_image"]), ci2(r["pooled_pixel"]), f"{w['gl']} / {w['me']} / {w['pi']}"])
    rows.append(
        [
            f"BRISC U-Net, {m['reference']['set']} (literature; official-test result, leakage-affected by our audit)",
            f"{m['reference']['weighted_miou']} (variant not stated)",
            "—",
            "—",
        ]
    )
    return table(
        ["set", "weighted mIoU per-image (x100)", "weighted mIoU pooled (x100)", "weights gl / me / pi"],
        rows,
        path_of("p4_brisc_comparison"),
    )


def t_counterfactual() -> list[str]:
    rows = []
    for row, name in ROWS:
        block = metrics("p4_seg_eval_internal_test")["counterfactual"][row]
        groups = [("all tumor", block["overall"])] + [(CLASS[c], block["per_class"][c]) for c in CLASS]
        rows += [
            [
                name,
                g,
                str(b["n"]),
                str(b["n_became_empty"]),
                ci(b["mean_area_change_pct"], signed=True),
                ci(b["delta_mean_dice"], signed=True),
            ]
            for g, b in groups
        ]
    return table(
        [
            "row",
            "group (internal-test, non-identity)",
            "n",
            "masks that disappeared",
            "summed area change %",
            "Δ mean Dice",
        ],
        rows,
        path_of("p4_seg_eval_internal_test") + " → counterfactual",
    )


def t_pipeline() -> list[str]:
    rows = []
    for r in metrics("p4_pipeline_metrics")["rows"].values():
        t, nt = r["tumor"]["overall"], r["no_tumor"]
        rows.append(
            [
                r["label"],
                ci(t["stats"]["mean_dice"]),
                ci(t["stats"]["useful_0.5"]),
                f"{t['counts']['useful_0.5']}/{t['n']}",
                f"{t['counts']['fully_correct']}/{t['n']}",
                f"{nt['k_false_mask']}/{nt['n']}",
                str(t["n_missed_by_classifier"]),
            ]
        )
    return table(
        [
            "row (internal-test)",
            "mean Dice",
            "useful localization (Dice ≥ 0.5)",
            "useful k/n",
            "fully correct k/n",
            "no-tumor false masks",
            "tumors missed by the classifier",
        ],
        rows,
        path_of("p4_pipeline_metrics") + " → rows",
    )


def t_lost() -> list[str]:
    m = metrics("p4_pipeline_metrics")
    blocks = [("primary_A15", m["lost_tumor_images"]), *m["lost_tumor_images_other_rows"].items()]
    causes = ("classifier_miss", "unet_empty_mask", "unet_no_overlap", "unet_low_overlap")
    rows = [
        [m["rows"][key]["label"], str(b["n"]), *[str(b["by_cause"].get(c, 0)) for c in causes]] for key, b in blocks
    ]
    return table(["row", "lost tumor images", *causes], rows, path_of("p4_pipeline_metrics") + " → lost_tumor_images")


def t_class_standardized() -> list[str]:
    rows = []
    for s in SETS:
        d = metrics("p4_seg_exploratory")["class_standardized"]["sets"][s]["dice"]
        share = ["—", "—"]
        if s != "internal_test":
            share = [
                f"{d[k]['class_mix']:+.4f} / {d[k]['within_class']:+.4f}"
                for k in ("decomposition", "decomposition_other_order")
            ]
        n = d["n_per_class"]
        rows.append(
            [
                set_label(s),
                f"{n['gl']} / {n['me']} / {n['pi']}",
                f"{d['observed_mean']:.4f}",
                f"{d['standardized_to_internal_mix']:.4f}",
                f"{d['gap_vs_internal']:+.4f}",
                *share,
            ]
        )
    return table(
        [
            "set",
            "n gl / me / pi",
            "mean Dice",
            "Dice at internal-test mix",
            "gap vs internal-test",
            "class mix / within class",
            "other order: mix / within",
        ],
        rows,
        path_of("p4_seg_exploratory") + " → class_standardized",
    )


def t_partner() -> list[str]:
    rows = []
    for g in metrics("p4_seg_exploratory")["official_partner_location"]["groups"].values():
        n = g["n_per_class"]
        mix = " / ".join(str(n.get(c, 0)) for c in (*CLASS, "no"))
        cell = ci(g["primary"]["mean_dice"]) if "primary" in g else "counts only"
        rows.append([f"{official_label()} · {g['label']}", f"{g['n']} ({g['n_tumor']})", mix, cell])
    return table(
        ["set · partner group", "n (tumor)", "gl / me / pi / no", "mean Dice, tumor images"],
        rows,
        path_of("p4_seg_exploratory") + " → official_partner_location",
    )


def t_partner_by_class() -> list[str]:
    rows = []
    for g in metrics("p4_seg_exploratory")["partner_by_class"]["groups"].values():
        cells = [f"{ci(g['per_class'][c]['mean_dice'])} (n={g['per_class'][c]['n']})" for c in CLASS]
        rows.append(
            [f"{official_label()} · {g['label']}", *cells, ci(g["mean_dice"]), ci(g["mean_dice_at_group_e_mix"])]
        )
    return table(
        ["set · partner group", *CLASS.values(), "group mean Dice (own mix)", "re-weighted to group (e)'s class mix"],
        rows,
        path_of("p4_seg_exploratory") + " → partner_by_class",
    )


def t_linked() -> list[str]:
    sets = metrics("p4_seg_exploratory")["internal_linked_through_split_group_all"]["sets"]
    rows = []
    for key, name in (("trained_on", "linked to training images"), ("any_dev", "linked to any dev image")):
        s = sets[key]
        d = s["dice_tumor_unet_primary"]
        rows.append(
            [
                name,
                f"{s['n']} ({s['n_tumor']})",
                str(s["n_groups"]),
                ci(d["linked"]["mean_dice"]),
                ci(d["other"]["mean_dice"]),
                ci(d["difference_linked_minus_other"]["mean_dice"], signed=True),
                f"{d['at_linked_class_mix']['difference']:+.4f}",
                str(s["n_with_official_test_on_shortest_path"]),
            ]
        )
    return table(
        [
            "internal-test subset",
            "images (tumor)",
            "groups",
            "mean Dice linked",
            "mean Dice other",
            "linked − other",
            "difference at linked class mix",
            "paths through an official-test image",
        ],
        rows,
        path_of("p4_seg_exploratory") + " → internal_linked_through_split_group_all",
    )


def t_val_binary() -> list[str]:
    rows = [
        [
            v["run_id"],
            v["row"],
            str(v["n"]),
            str(v["tumor_empty"]),
            str(v["no_tumor_fp"]),
            f"{v['accuracy']:.4f}",
            f"`{v['json']}`",
        ]
        for v in metrics("p4_report_facts")["val_derived_binary_ge_99"]
    ]
    return table(
        ["run ID", "row", "n val", "empty predictions on tumor", "no-tumor FP", "derived accuracy", "JSON"],
        rows,
        path_of("p4_report_facts"),
    )


def t_test_overlap() -> list[str]:
    keys = (
        "n_images",
        "n_basename_in_training",
        "n_sha256_identical_to_a_training_image",
        "n_sharing_split_group_with_training",
        "n_with_tier1_near_duplicate_in_training",
        "n_sharing_split_group_all_with_training",
    )
    rows = []
    for s in SETS:
        c = metrics(f"p4_seg_eval_{s}")["leakage_check"]
        b = metrics("p4_seg_metrics")["sets"][s]["rows"]
        rows.append(
            [set_label(s), *[str(c[k]) for k in keys], *[f"{b[r]['derived_binary']['accuracy']:.4f}" for r, _ in ROWS]]
        )
    return table(
        [
            "set",
            "n",
            "same file name",
            "byte-identical",
            "same split_group",
            "tier-1 near-duplicate",
            "same split_group_all",
            "derived accuracy, min_area 42",
            "derived accuracy, min_area 0",
        ],
        rows,
        path_of(*[f"p4_seg_eval_{s}" for s in SETS]),
    )


def t_bundle() -> list[str]:
    rows = [
        [f"`{f['file']}`", f"{f['bytes']:,}", f"{f['mb']:.1f}", f"{f['mib']:.1f}", f"`{f['sha256']}`"]
        for f in metrics("p4_report_facts")["bundle"]
    ]
    return table(["file", "bytes", "MB", "MiB", "sha256"], rows, path_of("p4_report_facts"))


TABLES: dict[str, Callable[[], list[str]]] = {
    name[2:]: fn for name, fn in globals().items() if name.startswith("t_") and callable(fn)
}


def render_documents() -> None:
    for template, document, marker in TARGETS:
        body = render(template.read_text(encoding="utf-8"))
        current = document.read_text(encoding="utf-8") if marker else ""
        document.write_text(merged(current, body, marker), encoding="utf-8")
        print("->", F.rel(document))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", action="store_true", help="render the documents only")
    if not parser.parse_args().docs:
        path = METRICS / FACTS_NAME
        cfg = json.loads((METRICS / f"{RUN}_internal_test_seg.json").read_text())["config"]
        write_metrics_json(
            path,
            run_id=FACTS_ID,
            phase=4,
            task="REP",
            cfg={**cfg, "report": "phase_4_facts"},
            metrics=facts(),
            artifacts=[F.rel(path)],
            split="no evaluation (collected from saved JSON files and model files)",
        )
        print("->", F.rel(path))
        metrics.cache_clear()
    render_documents()


if __name__ == "__main__":
    main()
