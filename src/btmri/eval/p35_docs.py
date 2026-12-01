"""Write the P3.5 tables into docs/phases/PHASE_3_LOG.md and the run rows into docs/03_EXPERIMENTS.md, from the JSON files only.

``python -m btmri.eval.p35_docs``  (idempotent: the log block is replaced, existing experiment rows are not repeated)
"""

from __future__ import annotations

import json

from btmri.utils.paths import DOCS, METRICS, PHASE_DOCS

BEGIN, END = "<!-- p3-5:begin -->", "<!-- p3-5:end -->"
DATE = "2026-11-26"
CLASS_NAMES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}
PLANE_NAMES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
RULE_NAMES = {
    "argmax": "plain argmax",
    "t_rule": "t_rule (sens ≥ 0.98)",
    "t_keep": "t_keep (sens ≥ argmax)",
    "t_0.5": "t = 0.5",
}


def _read(name: str) -> dict:
    return json.loads((METRICS / name).read_text())


def _ci(point: float, ci: dict) -> str:
    return f"{point:.4f} [{ci['lo']:.4f}, {ci['hi']:.4f}]"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(map(str, r)) + " |" for r in rows
    ]


def cv_section() -> list[str]:
    d = _read("p3_cv5_resnet50.json")["metrics"]
    folds = d["folds"]
    out = ["### 5-fold CV of the final recipe (argmax) — `reports/metrics/p3_cv5_resnet50.json`"]
    out += _table(
        [
            "fold",
            "run ID",
            "n train / val",
            "val macro-F1 [95% CI]",
            "balanced acc.",
            "accuracy",
            "tumor sens.",
            "tumor spec.",
            "ECE",
            "best / stop epoch",
            "train macro-F1",
            "gap",
        ],
        [
            [
                f["fold"],
                f["run_id"],
                f"{f['n_train']} / {f['n_val']}",
                _ci(f["val_macro_f1"], f["val_macro_f1_ci95"]),
                f"{f['val_balanced_accuracy']:.4f}",
                f"{f['val_accuracy']:.4f}",
                f"{f['tumor_sensitivity']:.4f}",
                f"{f['tumor_specificity']:.4f}",
                f"{f['ece']:.4f}",
                f"{f['best_epoch']} / {f['early_stop_epoch']}",
                f"{f['train_eval_macro_f1']:.4f}",
                f"{f['train_minus_val_macro_f1']:.4f}",
            ]
            for f in folds
        ],
    )
    out += ["", "**Per-class F1** (same JSON)"]
    out += _table(
        ["fold", *CLASS_NAMES.values()], [[f["fold"], *(f"{f[f'f1_{c}']:.4f}" for c in CLASS_NAMES)] for f in folds]
    )
    labels = {
        "val_macro_f1": "val macro-F1",
        "val_balanced_accuracy": "balanced accuracy",
        "val_accuracy": "accuracy",
        **{f"f1_{c}": f"F1 {n}" for c, n in CLASS_NAMES.items()},
        "tumor_sensitivity": "tumor sensitivity",
        "tumor_specificity": "tumor specificity",
        "ece": "ECE",
        "train_eval_macro_f1": "train macro-F1 (eval mode)",
        "train_minus_val_macro_f1": "train − val",
    }
    a, b = d["summary_all_5_folds"], d["summary_folds_1_to_4"]
    out += ["", "**Mean ± std (ddof = 1)** (same JSON)"]
    out += _table(
        ["quantity", "all 5 folds", "folds 1–4 only"],
        [
            [name, f"{a[k]['mean']:.4f} ± {a[k]['std']:.4f}", f"{b[k]['mean']:.4f} ± {b[k]['std']:.4f}"]
            for k, name in labels.items()
        ],
    )
    out += ["", d["note"]]
    if d["red_flag_folds"]:
        out += [
            "",
            f"**RED FLAG (L8):** folds {d['red_flag_folds']} reached val accuracy ≥ 0.99; see the LEAKAGE CHECK paragraph below.",
        ]
    else:
        worst = max(f["val_accuracy"] for f in folds)
        out += ["", f"Red flag (L8): highest fold val accuracy {worst:.4f} < 0.99, so no LEAKAGE CHECK paragraph."]
    return out


def calibration_section() -> list[str]:
    d = _read("p3_calibration.json")["metrics"]
    out = [f"### Temperature scaling, fold-0 val ({d['model_run_id']}) — `reports/metrics/p3_calibration.json`"]
    out += _table(
        ["quantity", "before (T = 1)", f"after (T = {d['temperature']:.4f})"],
        [
            ["NLL", f"{d['nll_before']:.4f}", f"{d['nll_after']:.4f}"],
            [f"ECE ({d['ece_n_bins']} bins)", f"{d['ece_before']:.4f}", f"{d['ece_after']:.4f}"],
        ],
    )
    temps = ", ".join(f"{p['temperature']:.3f}" for p in d["cross_fit"]["parts"])
    out += [
        "",
        f"- Cross-fitted ECE (honesty check; {d['cross_fit']['method']}): **{d['ece_cross_fitted']:.4f}**; T per part: {temps}. "
        "The official T is the full-val fit.",
        f"- n = {d['n']} rows, {d['n_split_groups']} split groups. Argmax unchanged: {d['argmax_unchanged']}. The saved val logits "
        f"reproduce the checkpoint (max abs difference {d['reproduces_checkpoint']['max_abs_logit_diff']}).",
        f"- Saved: `{d['calibration_file']}`.",
    ]
    return out


def threshold_section() -> list[str]:
    d = _read("p3_threshold.json")["metrics"]
    out = [
        f"### Tumor threshold candidates on T-scaled fold-0 val — `reports/metrics/p3_threshold.json`",
        f"n = {d['n']} ({d['n_tumor']} tumor, {d['n_no_tumor']} no tumor); {d['tie_rule']}.",
    ]
    out += _table(
        ["rule", "t", "sensitivity", "specificity", "FN", "FP", "PPV", "NPV", "4-class macro-F1", "balanced acc."],
        [
            [
                RULE_NAMES[k],
                "—" if c["threshold"] is None else f"{c['threshold']:.4f}",
                f"{c['sensitivity']:.4f}",
                f"{c['specificity']:.4f}",
                c["fn"],
                c["fp"],
                f"{c['ppv']:.4f}",
                f"{c['npv']:.4f}",
                f"{c['macro_f1']:.4f}",
                f"{c['balanced_accuracy']:.4f}",
            ]
            for k, c in d["candidates"].items()
        ],
    )
    out += [
        "",
        f"**Status: {d['status']}**"
        + ("" if not d["status_reasons"] else " — " + "; ".join(d["status_reasons"]) + "."),
        f"Threshold file: {('`' + d['threshold_file'] + '`') if d['threshold_file'] else 'not written'}.",
    ]
    return out


def plane_section() -> list[str]:
    d = _read("p3_plane_eval.json")["metrics"]
    s, t = d["sections"]["val"], d["training"]
    o = s["overall"]
    out = [
        f"### Plane classifier {d['model_run_id']}, fold-0 val — `reports/metrics/p3_plane_eval.json`",
        f"{t['model']}; train {t['n_train']} images ({t['n_train_dropped_plane_noisy']} plane_label_noisy dropped), "
        f"best / early-stop epoch {t['best_epoch']} / {t['early_stop_epoch']}, train macro-F1 (eval mode) "
        f"{t['train_eval_no_aug_macro_f1']:.4f}, train − val {t['train_minus_val_macro_f1']:.4f}.",
        f"Overall (n = {s['n']}, {s['n_errors']} errors): accuracy {_ci(o['accuracy'], s['ci95']['accuracy'])}, macro-F1 "
        f"{_ci(o['macro_f1'], s['ci95']['macro_f1'])}, balanced accuracy {o['balanced_accuracy']:.4f}.",
        "",
    ]
    out += _table(
        [
            "true plane",
            "n",
            "precision",
            "recall (= accuracy) [95% CI]",
            "F1",
            *(f"→ {PLANE_NAMES[c]}" for c in s["class_order"]),
        ],
        [
            [
                PLANE_NAMES[c],
                o["per_class"][c]["support"],
                f"{o['per_class'][c]['precision']:.4f}",
                _ci(s["per_plane"][c]["accuracy"], s["per_plane"][c]["ci95"]),
                f"{o['per_class'][c]['f1']:.4f}",
                *o["confusion_matrix"][i],
            ]
            for i, c in enumerate(s["class_order"])
        ],
    )
    out += ["", "**Plane accuracy within each tumor class**"]
    out += _table(
        ["tumor class", "n", "correct", "accuracy [95% CI]"],
        [
            [CLASS_NAMES[c], b["n"], b["n_correct"], _ci(b["accuracy"], b["ci95"])]
            for c, b in ((c, s["per_tumor_class"][c]) for c in CLASS_NAMES)
        ],
    )
    noisy = s["label_noisy"]
    out += ["", f"**`plane_label_noisy` val images** (n = {noisy['n']}; {noisy['note']})"]
    out += (
        _table(
            ["image", "tumor class", "filename plane", "predicted plane", "highest probability"],
            [
                [
                    x["image_id"],
                    CLASS_NAMES[x["tumor_class"]],
                    x["filename_plane"],
                    x["predicted_plane"],
                    f"{max(x['probs'].values()):.4f}",
                ]
                for x in noisy["images"]
            ],
        )
        if noisy["images"]
        else ["none"]
    )
    checks = d["loader_checks"]
    out += [
        "",
        f"Loader checks: train {checks['train']['n']} / val {checks['val']['n']} images, 0 plane_label_noisy, 0 non-dev "
        "(so 0 test or excluded) ids.",
        d["red_flag_note"] + ".",
    ]
    return out


def captions() -> list[str]:
    c, t = _read("p3_calibration.json")["metrics"], _read("p3_threshold.json")["metrics"]
    s = _read("p3_plane_eval.json")["metrics"]["sections"]["val"]
    return [
        "### Figure captions",
        f"- `reports/figures/p3_reliability.png` — *Caption:* accuracy against mean confidence in 15 confidence bins on fold-0 val, "
        f"before and after temperature scaling (T = {c['temperature']:.3f}; ECE {c['ece_before']:.4f} → {c['ece_after']:.4f}), with the "
        "number of images in each bin below; most images sit in the highest bins, so sparse bins move a lot.",
        f"- `reports/figures/p3_threshold_curve.png` — *Caption:* tumor sensitivity and specificity against the threshold on calibrated "
        f"P(tumor), fold-0 val, with the t_rule, t_keep and 0.5 candidates and the plain-argmax operating point (dotted lines); "
        f"right panel zoomed. Status of the rule: {t['status']}.",
        f"- `reports/figures/p3_plane_cm_val.png` — *Caption:* plane classifier confusion matrix on fold-0 val as counts and as shares "
        f"of each true plane (n = {s['n']}, accuracy {s['overall']['accuracy']:.4f}).",
    ]


def markdown() -> str:
    parts = [cv_section(), calibration_section(), threshold_section(), plane_section(), captions()]
    return "\n\n".join("\n".join(p) for p in parts)


def experiment_rows() -> list[tuple[str, str]]:
    """(first cell, full row) of every P3.5 run, in registry order."""
    cv = _read("p3_cv5_resnet50.json")["metrics"]
    cal, thr = _read("p3_calibration.json")["metrics"], _read("p3_threshold.json")["metrics"]
    plane = _read("p3_plane_eval.json")["metrics"]
    s, t = plane["sections"]["val"], plane["training"]
    reg = _read("p3_regularization_ablation.json")["metrics"]
    rows = []

    def add(run: str, model: str, cfg: str, val: str, json_names: list[str], note: str) -> None:
        paths = ", ".join(f"`reports/metrics/{n}`" for n in json_names)
        rows.append((run, f"| {run} | {DATE} | {model} | {cfg} | {val} | — | — | {paths} | {note} |"))

    add(
        "P3-REP-005 (regenerated)",
        "— (aggregation, no fit)",
        "`ablation_report regularization`",
        f"numbers identical (asserted); effective_downscale final {reg['final_recipe']['effective_downscale']}, no-aug "
        f"{reg['no_aug']['effective_downscale']}",
        ["p3_regularization_ablation.json"],
        "adds `effective_downscale`",
    )
    for f in cv["folds"][1:]:
        add(
            f["run_id"],
            "resnet50 (pretrained)",
            f"final recipe, fold {f['fold']}, seed 42",
            f"macro-F1 {_ci(f['val_macro_f1'], f['val_macro_f1_ci95'])}; tumor sens {f['tumor_sensitivity']:.4f}",
            [f"{f['run_id']}.json", f"{f['run_id']}_val.json", "p3_cv5_resnet50.json"],
            f"CV fold {f['fold']}; no selection",
        )
    a, b = cv["summary_all_5_folds"]["val_macro_f1"], cv["summary_folds_1_to_4"]["val_macro_f1"]
    add(
        "P3-REP-008",
        "— (aggregation, no fit)",
        "`cv_report` folds 0–4",
        f"CV macro-F1 {a['mean']:.4f} ± {a['std']:.4f} (folds 1–4: {b['mean']:.4f} ± {b['std']:.4f})",
        ["p3_cv5_resnet50.json"],
        "recipe stability",
    )
    add(
        "P3-REP-009",
        cal["model_run_id"],
        "`calibration_report`: temperature scaling on fold-0 val",
        f"T {cal['temperature']:.4f}; ECE {cal['ece_before']:.4f} → {cal['ece_after']:.4f} (cross-fitted {cal['ece_cross_fitted']:.4f})",
        ["p3_calibration.json"],
        "calibration.json written",
    )
    r = thr["candidates"]["t_rule"]
    add(
        "P3-REP-010",
        thr["model_run_id"],
        "`calibration_report`: threshold candidates, T-scaled fold-0 val",
        f"t_rule {r['threshold']:.4f}: sens {r['sensitivity']:.4f}, spec {r['specificity']:.4f}",
        ["p3_threshold.json"],
        thr["status"],
    )
    if (METRICS / "p3_cv_replicates.json").exists():
        d = _read("p3_cv_replicates.json")["metrics"]
        for r in d["replicates"]:
            add(
                r["replicate"],
                "resnet50 (pretrained)",
                f"UNPLANNED repeat of {r['original']} (second script launch), fold {r['fold']}",
                f"macro-F1 {r['val_macro_f1_replicate']:.4f}; max abs logit difference to {r['original']} {r['max_abs_logit_diff']}",
                [f"{r['replicate']}.json", f"{r['replicate']}_val.json", "p3_cv_replicates.json"],
                "duplicate, not used",
            )
        for run in d["aborted_without_metrics"]:
            add(
                run,
                "resnet50 (pretrained)",
                "UNPLANNED repeat (second script launch), interrupted during training",
                "—",
                ["p3_cv_replicates.json"],
                "aborted, no metrics, not used",
            )
        add(
            "P3-REP-012",
            "— (comparison, no fit)",
            "`cv_report --replicates`",
            f"{len(d['replicates'])} repeats compared, {len(d['aborted_without_metrics'])} aborted",
            ["p3_cv_replicates.json"],
            "record of the second launch",
        )
    pid = plane["model_run_id"]
    add(
        pid,
        f"{t['model']} (pretrained)",
        "plane.yaml, fold 0, plane_label_noisy excluded, Downscale off, seed 42",
        f"accuracy {s['overall']['accuracy']:.4f}, macro-F1 {_ci(s['overall']['macro_f1'], s['ci95']['macro_f1'])}",
        [f"{pid}.json", f"{pid}_val.json", "p3_plane_eval.json"],
        "plane classifier (D-014); val only",
    )
    add(
        "P3-REP-011",
        pid,
        "`plane_report --splits val`",
        "val section",
        ["p3_plane_eval.json"],
        "test sections follow in P3.6",
    )
    return rows


def main() -> None:
    log = PHASE_DOCS / "PHASE_3_LOG.md"
    text = log.read_text()
    block = f"{BEGIN}\n{markdown()}\n{END}"
    if BEGIN in text:
        text = text[: text.index(BEGIN)] + block + text[text.index(END) + len(END) :]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    log.write_text(text)

    registry = DOCS / "03_EXPERIMENTS.md"
    lines = registry.read_text().split("\n")
    end = next(i for i, ln in enumerate(lines) if ln.startswith("## P4"))
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## P3"))
    existing = {ln.split("|")[1].strip() for ln in lines[start:end] if ln.startswith("|")}
    new = [row for first, row in experiment_rows() if first not in existing]
    last = max(i for i in range(start, end) if lines[i].startswith("|"))
    lines[last + 1 : last + 1] = new
    registry.write_text("\n".join(lines))
    print(f"log block written; {len(new)} experiment rows added")


if __name__ == "__main__":
    main()
