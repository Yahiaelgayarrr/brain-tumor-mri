"""P3.7: build the Phase 3 documents from templates, so that no number in them is typed by hand.

``python -m btmri.eval.phase_report``         write ``p3_report_facts.json`` and render the documents
``python -m btmri.eval.phase_report --docs``  render the documents only (facts JSON unchanged)

A template placeholder names its source: ``{{<json stem>:<key>/<key>|<format>}}`` reads ``reports/metrics/<stem>.json`` → metrics;
``{{table:<name>}}`` inserts a table built from the same files. A missing key raises, so a stale value cannot appear silently, and
a test renders the templates again and compares them with the committed documents. No model is loaded and no image is opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from btmri.eval import comparison_report as cr
from btmri.eval import final_report as F
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import DOCS, METRICS, REPO_ROOT

TEMPLATES = DOCS / "templates"
FACTS_NAME, FACTS_ID = "p3_report_facts.json", "P3-REP-023"
BUNDLE_RUNS = (F.CLS_RUN, F.PLN_RUN)
VOID_RUNS = ("P3-CLS-018", "P3-CLS-019", "P3-CLS-020")
L8_LIMIT = 0.99
GITHUB_LIMIT_BYTES = 100 * 1024 * 1024
REPORT = DOCS / "phases" / "PHASE_3_REPORT.md"
# (template, document, marker): with a marker only the text between <!-- marker:begin/end --> of the document is replaced
TARGETS = (
    (TEMPLATES / "PHASE_3_REPORT.md.tmpl", REPORT, None),
    (TEMPLATES / "DEFENSE_P3.md.tmpl", DOCS / "DEFENSE.md", "p3-defense"),
    (TEMPLATES / "PHASE_3_LOG_P37.md.tmpl", DOCS / "phases" / "PHASE_3_LOG.md", "p3-7"),
)
PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")
SETS = F.SETS
SET_NAME = F.SET_NAME
RULE = F.RULE_SHORT
CLASS = F.CLASS_NAMES


@lru_cache(maxsize=None)
def metrics(stem: str) -> dict:
    return json.loads((METRICS / f"{stem}.json").read_text())["metrics"]


def lookup(stem: str, path: str) -> Any:
    node: Any = metrics(stem)
    for key in path.split("/"):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def f4(x: float | None) -> str:
    return "—" if x is None else f"{x:.4f}"


def ci(rec: dict, signed: bool = False) -> str:
    return F.ci(rec, signed)


FORMATS: dict[str, Callable[[Any], str]] = {
    "": lambda v: f4(v) if isinstance(v, float) else str(v),
    "ci": ci,
    "sci": lambda v: ci(v, signed=True),
    "signed": lambda v: f"{v:+.4f}",
    "int": lambda v: f"{int(v):,}",
    "pct1": lambda v: f"{100 * v:.1f}%",
    "pct": lambda v: f"{v}%",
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


def merged(document: str, body: str, marker: str | None) -> str:
    """The document with the rendered body in place (whole file, or between the marker comments)."""
    if marker is None:
        return body
    begin, end = f"<!-- {marker}:begin -->", f"<!-- {marker}:end -->"
    head, found, rest = document.partition(begin)
    _, found_end, tail = rest.partition(end)
    if not found or not found_end:
        raise ValueError(f"marker {marker!r} missing in the document")
    return f"{head}{begin}\n{body.rstrip()}\n{end}{tail}"


# ------------------------------------------------------------------ facts that no earlier JSON holds
def bundle_files() -> list[dict]:
    out = []
    for run_id in BUNDLE_RUNS:
        for p in sorted((REPO_ROOT / "models" / run_id).iterdir()):
            out.append(
                {
                    "run_id": run_id,
                    "file": str(p.relative_to(REPO_ROOT)),
                    "bytes": p.stat().st_size,
                    "mb": p.stat().st_size / 1e6,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    "over_github_limit": p.stat().st_size > GITHUB_LIMIT_BYTES,
                }
            )
    return out


def val_binary_ge_limit() -> list[dict]:
    """Every P3 validation evaluation whose derived tumor-vs-no-tumor accuracy reaches the L8 limit (void repeats left out)."""
    out, seen = [], set()
    for path in sorted(METRICS.glob("P3-*_val*.json")):
        m = json.loads(path.read_text())["metrics"]
        run_id = path.name.split("_")[0]
        if run_id in VOID_RUNS or run_id.startswith("P3-PLN") or "rules" not in m:
            continue
        for rule, block in m["rules"].items():
            if rule == "t_rule":
                continue
            b = block["overall"]["panel"]["binary_tumor"]
            n = b["tp"] + b["tn"] + b["fp"] + b["fn"]
            acc = (b["tp"] + b["tn"]) / n
            if acc >= L8_LIMIT and (run_id, rule) not in seen:
                seen.add((run_id, rule))
                out.append(
                    {
                        "run_id": run_id,
                        "rule": rule,
                        "n": n,
                        "accuracy": acc,
                        "sensitivity": b["sensitivity"],
                        "specificity": b["specificity"],
                        "four_class_accuracy": block["overall"]["panel"]["accuracy"],
                        "json": str(path.relative_to(REPO_ROOT)),
                    }
                )
    return out


def facts() -> dict:
    arithmetic = metrics("p2_dedup_actions")["arithmetic"]
    n_train = metrics("p3_learning_curve")["points"][-1]["n_train"]
    cls_sha = metrics("p3_final_checks")["checkpoints_sha256"]
    bundle = bundle_files()
    for f in bundle:
        if f["file"].endswith("best.pt") and f["sha256"] != cls_sha[f["run_id"]]:
            raise ValueError(f"{f['file']} is not the checkpoint that was evaluated")
    cms = {}
    for s in SETS:
        e = metrics(f"p3_eval_{s}")
        order, cm = e["class_order"], e["rules"]["threshold"]["overall"]["panel"]["confusion_matrix"]
        cms[s] = {f"{order[i]}_as_{order[j]}": cm[i][j] for i in range(len(order)) for j in range(len(order))}
        cms[s]["n_errors"] = sum(cm[i][j] for i in range(len(order)) for j in range(len(order)) if i != j)
    test_log = F.log_rows(DOCS / "03_EXPERIMENTS.md")
    return {
        "bundle": bundle,
        "bundle_by_name": {f["file"].removeprefix("models/").replace("/", "__"): f for f in bundle},
        "val_derived_binary_ge_99": val_binary_ge_limit(),
        "n_val_derived_binary_ge_99": len(val_binary_ge_limit()),
        "n_model_training_rows": n_train,
        "train_pool": arithmetic["remaining"],
        "share_of_train_pool": n_train / arithmetic["remaining"],
        "confusions": cms,
        "p3_test_log_rows": len(test_log),
    }


# ------------------------------------------------------------------ tables
def table(header: list[str], rows: list[list[str]], source: str) -> list[str]:
    return [
        f"Source: {source}",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *["| " + " | ".join(r) + " |" for r in rows],
    ]


def path_of(*stems: str) -> str:
    return ", ".join(f"`reports/metrics/{s}.json`" for s in stems)


def t_ladder() -> list[str]:
    rows = [
        [
            r["rung"],
            r["run_id"],
            *[ci(r["sets"][s]["macro_f1"]) for s in ("val", "internal_test", "official")],
            " / ".join(f4(r["sets"]["internal_test"][k]["point"]) for k in ("tumor_sensitivity", "tumor_specificity")),
        ]
        for r in metrics("p3_baseline_vs_final")["rows"]
    ]
    return table(
        [
            "model",
            "run ID",
            "val macro-F1",
            "internal-test macro-F1",
            "official macro-F1 (leakage-affected)",
            "internal-test sens. / spec.",
        ],
        rows,
        path_of("p3_baseline_vs_final"),
    )


def _compare(recs: dict, stem: str) -> list[str]:
    rows = [
        [
            name,
            r["run_id"],
            ci(r["macro_f1_ci95"]),
            f4(r["recall_per_class"]["me"]),
            f4(r["tumor_sensitivity"]),
            f4(r["tumor_specificity"]),
            f4(r["ece"]),
            f"{r['parameters']:,}",
            f"{r['seconds_per_epoch_mean']:.1f}",
        ]
        for name, r in recs.items()
    ]
    return table(
        [
            "arm",
            "run ID",
            "val macro-F1",
            "recall meningioma",
            "tumor sens.",
            "tumor spec.",
            "ECE uncal.",
            "parameters",
            "s/epoch",
        ],
        rows,
        path_of(stem),
    )


def t_backbone() -> list[str]:
    return _compare(metrics("p3_backbone_comparison")["runs"], "p3_backbone_comparison")


def t_imbalance() -> list[str]:
    return _compare(metrics("p3_imbalance_comparison")["strategies"], "p3_imbalance_comparison")


def t_ablation() -> list[str]:
    names = {"downscale_on": "final recipe", "no_downscale": "no Downscale", "no_aug": "no augmentation"}
    gap = {r["run_id"]: r for r in metrics("p3_train_val_gap")["rows"]}
    rows = []
    for key, r in metrics("p3_downscale_ablation")["runs"].items():
        block = r["counterfactual"]
        variants = block.get("variants", block)
        a1 = variants["A1"]["non_identity"]
        a1 = a1.get("overall", a1)
        rows.append(
            [
                names[key],
                r["run_id"],
                ci(r["macro_f1_ci95"]),
                f4(gap[r["run_id"]]["gap"]),
                ci(a1["flip_rate"]),
                ci(a1["delta_p_no"], signed=True),
            ]
        )
    return table(
        ["arm", "run ID", "val macro-F1", "train − val", "val flip rate (A1)", "val ΔP(no tumor) (A1)"],
        rows,
        path_of("p3_downscale_ablation", "p3_train_val_gap"),
    )


def t_curve() -> list[str]:
    rows = [
        [
            f"{p['fraction']:.2f}",
            p["run_id"],
            str(p["n_train"]),
            ci(p["val_macro_f1_ci95"]),
            f4(p["train_eval_no_aug_macro_f1"]),
            f4(p["train_minus_val_macro_f1"]),
            f"{p['best_epoch']} / {p['early_stop_epoch']}",
        ]
        for p in metrics("p3_learning_curve")["points"]
    ]
    return table(
        ["fraction", "run ID", "n train", "val macro-F1", "train macro-F1", "train − val", "best / stop epoch"],
        rows,
        path_of("p3_learning_curve"),
    )


def t_cv() -> list[str]:
    m = metrics("p3_cv5_resnet50")
    rows = [
        [
            str(r["fold"]),
            r["run_id"],
            ci(r["val_macro_f1_ci95"]),
            f4(r["tumor_sensitivity"]),
            f4(r["tumor_specificity"]),
            f4(r["ece"]),
            f4(r["train_minus_val_macro_f1"]),
            f"{r['best_epoch']} / {r['early_stop_epoch']}",
        ]
        for r in m["folds"]
    ]
    s = m["summary_all_5_folds"]
    cell = lambda k: f"{s[k]['mean']:.4f} ± {s[k]['std']:.4f}"
    rows.append(
        [
            "mean ± std",
            "—",
            cell("val_macro_f1"),
            cell("tumor_sensitivity"),
            cell("tumor_specificity"),
            cell("ece"),
            cell("train_minus_val_macro_f1"),
            "—",
        ]
    )
    return table(
        [
            "fold",
            "run ID",
            "val macro-F1",
            "tumor sens.",
            "tumor spec.",
            "ECE uncal.",
            "train − val",
            "best / stop epoch",
        ],
        rows,
        path_of("p3_cv5_resnet50"),
    )


def t_calibration() -> list[str]:
    m = metrics("p3_calibration")
    rows = [
        ["T = 1", f4(m["nll_before"]), f4(m["ece_before"])],
        [f"T = {f4(m['temperature'])}", f4(m["nll_after"]), f4(m["ece_after"])],
        ["cross-fitted T", "—", f4(m["ece_cross_fitted"])],
    ]
    return table(["fold-0 val probabilities", "NLL", "ECE (15 bins)"], rows, path_of("p3_calibration"))


def t_threshold() -> list[str]:
    names = {
        "argmax": "plain argmax",
        "t_rule": "t_rule (pre-registered)",
        "t_keep": "t_keep (rejected)",
        "t_0.5": "t = 0.5 (A15, primary)",
    }
    rows = [
        [
            names[k],
            f4(c["threshold"]),
            f4(c["sensitivity"]),
            f4(c["specificity"]),
            str(c["fn"]),
            str(c["fp"]),
            f4(c["macro_f1"]),
        ]
        for k, c in metrics("p3_threshold")["candidates"].items()
    ]
    return table(
        ["rule", "t", "sensitivity", "specificity", "FN", "FP", "4-class macro-F1"], rows, path_of("p3_threshold")
    )


def t_sets() -> list[str]:
    rows = []
    for s in SETS:
        e = metrics(f"p3_eval_{s}")
        for r in F.RULES:
            o = e["rules"][r]["overall"]
            b = o["panel"]["binary_tumor"]
            rows.append(
                [
                    SET_NAME[s],
                    RULE[r],
                    str(o["n"]),
                    ci(o["ci95"]["accuracy"]),
                    ci(o["ci95"]["macro_f1"]),
                    ci(o["ci95"]["tumor_sensitivity"]),
                    ci(o["ci95"]["tumor_specificity"]),
                    f"{b['fn']} / {b['fp']}",
                ]
            )
    return table(
        ["set", "rule", "n", "accuracy", "macro-F1", "tumor sens.", "tumor spec.", "FN / FP"],
        rows,
        path_of(*[f"p3_eval_{s}" for s in SETS]),
    )


def t_panel() -> list[str]:
    rows = []
    for s in SETS:
        e = metrics(f"p3_eval_{s}")
        o = e["rules"]["threshold"]["overall"]["ci95"]
        rows.append(
            [
                SET_NAME[s],
                *[ci(o[k]) for k in ("balanced_accuracy", "macro_roc_auc_ovr", "tumor_roc_auc", "tumor_pr_auc")],
                f"{f4(e['ece']['temperature_scaled'])} ({f4(e['ece']['uncalibrated'])})",
            ]
        )
    return table(
        [
            "set (primary rule)",
            "balanced acc.",
            "macro ROC-AUC",
            "binary ROC-AUC",
            "binary PR-AUC",
            "ECE T-scaled (uncal.)",
        ],
        rows,
        path_of(*[f"p3_eval_{s}" for s in SETS]),
    )


def t_per_class() -> list[str]:
    rows = []
    for s in SETS:
        e = metrics(f"p3_eval_{s}")
        o = e["rules"]["threshold"]["overall"]
        for c in e["class_order"]:
            wide = " (wide, small n)" if c in o["small_n_classes"] else ""
            rows.append(
                [
                    SET_NAME[s],
                    CLASS[c] + wide,
                    str(o["panel"]["per_class"][c]["support"]),
                    *[ci(o["ci95"][f"{k}_{c}"]) for k in ("precision", "recall", "f1")],
                ]
            )
    return table(["set", "class", "n", "precision", "recall", "F1"], rows, path_of(*[f"p3_eval_{s}" for s in SETS]))


def t_confusion() -> list[str]:
    e = metrics("p3_eval_internal_test")
    order, cm = e["class_order"], e["rules"]["threshold"]["overall"]["panel"]["confusion_matrix"]
    rows = [[CLASS[c], *[str(v) for v in cm[i]]] for i, c in enumerate(order)]
    return table(["true \\ predicted", *[CLASS[c] for c in order]], rows, path_of("p3_eval_internal_test"))


def t_per_plane() -> list[str]:
    rows = []
    for s in SETS:
        for plane, v in metrics(f"p3_eval_{s}")["rules"]["threshold"]["per_plane"].items():
            c = v["ci95"]
            rows.append(
                [
                    SET_NAME[s],
                    plane,
                    str(v["n"]),
                    ci(c["accuracy"]),
                    ci(c["macro_f1"]),
                    ci(c["tumor_sensitivity"]),
                    ci(c["tumor_specificity"]),
                ]
            )
    return table(
        ["set (primary rule)", "plane", "n", "accuracy", "macro-F1", "tumor sens.", "tumor spec."],
        rows,
        path_of(*[f"p3_eval_{s}" for s in SETS]),
    )


def t_gap() -> list[str]:
    gap = metrics("p3_eval_official")["gap_official_minus_internal"]["rules"]
    rows = [[RULE[r], *[ci(gap[r][k], signed=True) for k in F.GAP_KEYS]] for r in F.RULES]
    return table(
        ["rule", "Δ macro-F1", "Δ accuracy", "Δ balanced acc."],
        rows,
        path_of("p3_eval_official") + " → gap_official_minus_internal",
    )


def t_partner() -> list[str]:
    rows = []
    for g in metrics("p3_eval_official")["leakage_by_partner_location"]["groups"].values():
        mix = " / ".join(str(g["n_per_class"][c]) for c in ("gl", "me", "pi", "no"))
        cells = ["counts only"] * 4
        if "rules" in g:
            cells = [
                ci(g["rules"]["threshold"]["accuracy"]),
                ci(g["rules"]["threshold"]["accuracy_tumor_images"]),
                ci(g["rules"]["argmax"]["accuracy_tumor_images"]),
                ci(g["rules"]["t_rule"]["accuracy_tumor_images"]),
            ]
        rows.append([g["label"], str(g["n"]), mix, *cells])
    return table(
        [
            "partner location",
            "n",
            "gl / me / pi / no",
            "accuracy (primary)",
            "tumor-image accuracy (primary)",
            "tumor-image accuracy (argmax)",
            "tumor-image accuracy (t_rule)",
        ],
        rows,
        path_of("p3_eval_official") + " → leakage_by_partner_location (official: paper-comparable, leakage-affected)",
    )


def t_counterfactual() -> list[str]:
    short = metrics("p3_shortcut_checks")
    rows = []
    for name, v in short["counterfactual"]["rules"]["threshold"]["variants"].items():
        block = v["non_identity"]
        groups = [("all tumor", block["overall"])] + [(CLASS[k], b) for k, b in block["per_class"].items()]
        groups += [(f"scale bin {k}", b) for k, b in block.get("per_scale_bin", {}).items()]
        rows += [
            [name, g, str(b["n"]), ci(b["flip_rate"]), ci(b["delta_p_no"], signed=True)]
            for g, b in groups
            if b.get("n")
        ]
    return table(
        ["variant", "group (non-identity)", "n", "flip rate to no tumor", "mean ΔP(no tumor)"],
        rows,
        path_of("p3_shortcut_checks"),
    )


def t_scale_bins() -> list[str]:
    bins = metrics("p3_shortcut_checks")["per_scale_bin"]["rules"]["threshold"]
    order = metrics("p3_eval_internal_test")["class_order"]
    rows = [
        [
            b,
            str(v["n"]),
            f4(v["accuracy"]),
            *[
                f"{f4(v['per_class'][c]['recall'])} (n={v['per_class'][c]['n']}{', sparse' if v['per_class'][c]['sparse'] else ''})"
                for c in order
            ],
        ]
        for b, v in bins.items()
    ]
    return table(["bin", "n", "accuracy", *[f"recall {CLASS[c]}" for c in order]], rows, path_of("p3_shortcut_checks"))


def t_plane() -> list[str]:
    rows = []
    for s, sec in metrics("p3_plane_eval")["sections"].items():
        name = SET_NAME.get(s, "fold-0 val")
        rows.append(
            [name, str(sec["n"]), str(sec["n_errors"]), ci(sec["ci95"]["accuracy"]), ci(sec["ci95"]["macro_f1"])]
        )
    return table(["set", "n", "errors", "accuracy", "macro-F1"], rows, path_of("p3_plane_eval"))


def t_val_binary() -> list[str]:
    rows = [
        [
            v["run_id"],
            RULE.get(v["rule"], v["rule"]),
            str(v["n"]),
            f4(v["accuracy"]),
            f4(v["sensitivity"]),
            f4(v["specificity"]),
            f4(v["four_class_accuracy"]),
            f"`{v['json']}`",
        ]
        for v in metrics("p3_report_facts")["val_derived_binary_ge_99"]
    ]
    return table(
        ["run ID", "rule", "n", "derived binary accuracy", "sensitivity", "specificity", "4-class accuracy", "JSON"],
        rows,
        path_of("p3_report_facts"),
    )


def t_bundle() -> list[str]:
    rows = [
        [f"`{f['file']}`", f"{f['bytes']:,}", f"{f['mb']:.1f}", f"`{f['sha256']}`"]
        for f in metrics("p3_report_facts")["bundle"]
    ]
    return table(["file", "bytes", "MB", "sha256"], rows, path_of("p3_report_facts"))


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", action="store_true", help="render the documents only")
    if not parser.parse_args().docs:
        path = METRICS / FACTS_NAME
        write_metrics_json(
            path,
            run_id=FACTS_ID,
            phase=3,
            task="REP",
            cfg=cr.comparison_config({"report": "phase_3_facts", "runs": list(BUNDLE_RUNS)}),
            metrics=facts(),
            artifacts=[F.rel(path)],
            split="no evaluation (collected from saved JSON files and model files)",
        )
        print("->", F.rel(path))
        metrics.cache_clear()
    render_documents()


if __name__ == "__main__":
    main()
