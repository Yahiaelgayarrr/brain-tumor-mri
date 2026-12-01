"""Write the P3.6 tables of PHASE_3_LOG.md and the experiment rows of 03_EXPERIMENTS.md from the JSON files (no hand-typed numbers).

``python -m btmri.eval.p36_docs``  Rewrites only the text between its own markers, so it can be re-run.
"""

from __future__ import annotations

import json

from btmri.eval import final_report as F
from btmri.eval.final_report import ci, num
from btmri.utils.metrics_io import repo_path
from btmri.utils.paths import DOCS, PHASE_DOCS

BEGIN, END = "<!-- p3-6:begin -->", "<!-- p3-6:end -->"
EXP_BEGIN, EXP_END = "<!-- p3-6-runs:begin -->", "<!-- p3-6-runs:end -->"


def _rec(name: str) -> dict:
    return json.loads((F.METRICS / name).read_text())


def _m(name: str) -> dict:
    return _rec(name)["metrics"]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *["| " + " | ".join(r) + " |" for r in rows]]


def collect() -> dict:
    return {
        "evals": {s: _m(f"p3_eval_{s}.json") for s in F.SETS},
        "ladder": _m("p3_baseline_vs_final.json"),
        "short": _m("p3_shortcut_checks.json"),
        "plane": _m("p3_plane_eval.json"),
        "checks": _m("p3_final_checks.json"),
        "edges": _m("p2_splits.json")["edge_level_audit"],
        "cv": _m("p3_cv5_resnet50.json"),
        "val_a15": _m(f"{F.CLS_RUN}_val_a15.json"),
    }


def rules_table(d: dict) -> list[str]:
    """What the three rules do differently: missed tumors, false alarms, and how often primary and argmax disagree."""
    paths = F.Paths()
    rows = []
    for s in F.SETS:
        df = F.predictions(paths, F.CLS_RUN, s)
        differ = int((df["pred_argmax"] != df["pred_threshold"]).sum())
        for r in F.RULES:
            p = d["evals"][s]["rules"][r]["overall"]["panel"]
            b = p["binary_tumor"]
            rows.append(
                [
                    F.SET_NAME[s],
                    F.RULE_SHORT[r],
                    str(b["fn"]),
                    str(b["fp"]),
                    num(b["ppv"]),
                    num(b["npv"]),
                    num(b["f1"]),
                    num(p["accuracy"]),
                    num(p["macro_f1"]),
                    str(differ) if r == "threshold" else "—",
                ]
            )
    return _table(
        [
            "set",
            "rule",
            "missed tumors (FN)",
            "false alarms (FP)",
            "PPV",
            "NPV",
            "binary F1",
            "4-class accuracy",
            "4-class macro-F1",
            "images where primary ≠ argmax",
        ],
        rows,
    )


def assert_sentences_hold(d: dict) -> None:
    """The fixed sentences below state outcomes; refuse to write them if the numbers say otherwise."""
    gap = d["evals"]["official"]["gap_official_minus_internal"]["rules"]["threshold"]
    paths = F.Paths()
    same = all(
        (lambda df: (df["pred_argmax"] == df["pred_threshold"]).all())(F.predictions(paths, F.CLS_RUN, s))
        for s in F.SETS
    )
    if not (
        same
        and d["short"]["red_flag"]["max_flip_rate"] == 0
        and not d["checks"]["red_flags"]["accuracy_ge_99"]
        and all(gap[k]["lo"] < 0 < gap[k]["hi"] for k in ("macro_f1", "accuracy"))
    ):
        raise AssertionError("the P3.6 results no longer match the sentences in p36_docs; rewrite them")


def log_section(d: dict) -> str:
    ev, short, checks, edges = d["evals"], d["short"], d["checks"], d["edges"]
    flags = checks["red_flags"]
    assert_sentences_hold(d)
    order = ev["internal_test"]["class_order"]
    lines = ["### Headline results, primary rule — `reports/metrics/p3_eval_<set>.json` → rules.threshold"]
    rows = []
    for s in F.SETS:
        o = ev[s]["rules"]["threshold"]["overall"]
        rows.append(
            [
                F.SET_NAME[s],
                str(o["n"]),
                *[ci(o["ci95"][k]) for k in ("accuracy", "macro_f1", "tumor_sensitivity", "tumor_specificity")],
                num(ev[s]["ece"]["temperature_scaled"]),
                num(ev[s]["ece"]["uncalibrated"]),
            ]
        )
    lines += _table(
        ["set", "n", "accuracy", "macro-F1", "tumor sens.", "tumor spec.", "ECE T-scaled", "ECE uncal."], rows
    )
    lines += [
        "",
        f"Every official row is **{ev['official']['row_label']}**. All tables of this task: `reports/metrics/p3_headline_table.md`.",
        "",
        "### The three decision rules — `p3_eval_<set>.json` → rules.*.overall.panel",
        *rules_table(d),
        "",
    ]

    gap = ev["official"]["gap_official_minus_internal"]["rules"]["threshold"]
    over = ev["official"]["near_duplicates_vs_model_training"]
    dup = ev["official"]["by_train_near_duplicate"]
    me = {s: ev[s]["rules"]["threshold"]["overall"] for s in ("clean_t1", "clean_t2")}
    n_deg = {
        s: max(
            v["n_degenerate"]
            for r in ev[s]["rules"].values()
            for b in r["per_plane"].values()
            for v in b["ci95"].values()
        )
        for s in F.SETS
    }
    lines += [
        "### Reading the results",
        f"- **Official vs internal-test:** Δ macro-F1 {ci(gap['macro_f1'], True)}, Δ accuracy {ci(gap['accuracy'], True)} "
        "(`p3_eval_official.json` → gap_official_minus_internal). No inflation of the official score is visible. Both intervals "
        "include zero but do not rule out a small gap either way, and the two sets also differ in class mix.",
        f"- **Why the 56.6% may not show:** of the {over['n_with_train_near_duplicate']} official images with a near-duplicate in official train, "
        f"{over['counts']['in_model_training_rows']} have one among the {over['n_model_training_rows']} images this model was trained on; "
        f"{over['counts']['else_in_internal_test']} point only to internal-test and {over['counts']['else_in_fold0_val']} to fold-0 val "
        "(`p3_eval_official.json` → near_duplicates_vs_model_training). A model trained on all of official train would have every "
        "one of them in its training data. This is a likely explanation, not a tested one: it is a count, and no score was split by it.",
        f"- **With / without a train near-duplicate** (`p3_eval_official.json` → by_train_near_duplicate): tumor-image accuracy "
        f"{ci(dup['yes']['rules']['threshold']['accuracy_tumor_images'])} (yes, n = {dup['yes']['n']}) vs "
        f"{ci(dup['no']['rules']['threshold']['accuracy_tumor_images'])} (no, n = {dup['no']['n']}). All no-tumor images are in the 'no' group, so "
        "the 4-class macro-F1 of the 'yes' group is undefined; the groups differ in class mix and are not a controlled comparison.",
        f"- **Clean sets:** accuracy stays close to internal-test while macro-F1 is lower, mostly through meningioma (and, in clean-t2, "
        f"pituitary, {me['clean_t2']['panel']['per_class']['pi']['support']} images): meningioma recall "
        f"{ci(me['clean_t1']['ci95']['recall_me'])} on {me['clean_t1']['panel']['per_class']['me']['support']} images (clean-t1) and "
        f"{ci(me['clean_t2']['ci95']['recall_me'])} on {me['clean_t2']['panel']['per_class']['me']['support']} (clean-t2), both wide (small n). "
        "The clean lists keep the official images without a look-alike in train, which is also a selection of unusual images (D-007), "
        "so the drop cannot be attributed to leakage alone.",
        f"- **Bootstrap:** no degenerate resample in any overall interval; per-plane intervals have up to {n_deg['clean_t1']} (clean-t1) and "
        f"{n_deg['clean_t2']} (clean-t2) degenerate resamples of 1,000 (a class not drawn), reported per interval as `n_degenerate`.",
        "- **ROC-AUC, PR-AUC and ECE** use the calibrated (T-scaled) probabilities.",
        "",
    ]

    probe = short["scale_only_probe_internal_test"]
    flag = short["red_flag"]
    first = short["counterfactual"]["rules"]["threshold"]["variants"]
    bins = short["per_scale_bin"]["rules"]["threshold"]
    low = min(
        (v["per_class"][c]["recall"], b, c, v["per_class"][c]["n"])
        for b, v in bins.items()
        for c in order
        if not v["per_class"][c]["sparse"]
    )
    lines += [
        "### A12 shortcut checks — `reports/metrics/p3_shortcut_checks.json`",
        *_table(
            ["variant", "n_tumor", "n_identity", "non-identity n", "flip rate (primary)", "ΔP(no)"],
            [
                [
                    v,
                    str(r["n_tumor"]),
                    str(r["n_identity"]),
                    str(r["non_identity"]["overall"]["n"]),
                    ci(r["non_identity"]["overall"]["flip_rate"]),
                    ci(r["non_identity"]["overall"]["delta_p_no"], True),
                ]
                for v, r in first.items()
            ],
        ),
        "",
        f"Largest flip rate of any rule, variant, class or bin: {num(flag['max_flip_rate'])} (limit {flag['flip_rate_limit']:.2f}). Shrinking a tumor image "
        "to the no-tumor source's resolution never turned a tumor call into 'no tumor'; P(no) rises by a very small amount. The test covers "
        "this one direction and this one resolution cue, not every difference between the sources.",
        f"Scale-only probe on internal-test: macro-F1 {ci(probe['macro_f1'])}, sensitivity {ci(probe['tumor_sensitivity'])}, specificity "
        f"{ci(probe['tumor_specificity'])}. Lowest non-sparse per-class recall by scale bin: {num(low[0])} ({F.CLASS_NAMES[low[2]]}, {low[1]}, n = {low[3]}).",
        "",
    ]

    plane = d["plane"]["sections"]
    rows = []
    for s in F.SETS:
        sec = plane[s]
        noisy = sec["label_noisy"]["images"]
        rows.append(
            [
                F.SET_NAME[s],
                str(sec["n"]),
                num(sec["overall"]["accuracy"]),
                *[f"{sec['per_tumor_class'][c]['n_correct']}/{sec['per_tumor_class'][c]['n']}" for c in order],
                f"{len(noisy)} ({sum(x['agrees_with_filename'] for x in noisy)} agree with the filename)",
            ]
        )
    lines += [
        "### Plane classifier per-class checks — `reports/metrics/p3_plane_eval.json`",
        *_table(
            [
                "set",
                "n",
                "accuracy",
                *[f"correct, {F.CLASS_NAMES[c]}" for c in order],
                "plane_label_noisy (in no metric)",
            ],
            rows,
        ),
        "Accuracy ≥ 99% is exempt from L8 for the plane task. On the official set the parquet holds the metric rows only; with the "
        "noisy-label images listed apart they add up to the 1,000 released images.",
        "",
    ]

    lad = {r["rung"]: r["sets"] for r in d["ladder"]["rows"]}
    lines += [
        "### Baseline vs final, internal-test and official — `reports/metrics/p3_baseline_vs_final.json`",
        *_table(
            ["model", "internal-test macro-F1", "official macro-F1 (leakage-affected)", "internal-test sens. / spec."],
            [
                [
                    r,
                    ci(s["internal_test"]["macro_f1"]),
                    ci(s["official"]["macro_f1"]),
                    f"{num(s['internal_test']['tumor_sensitivity']['point'])} / {num(s['internal_test']['tumor_specificity']['point'])}",
                ]
                for r, s in lad.items()
            ],
        ),
        "",
    ]

    acc = flags["derived_binary_accuracy"]
    thumb, small = lad["8x8 thumbnail probe"]["internal_test"], lad["small CNN"]["internal_test"]
    inner = edges["modelling_set"]
    cv_perfect = (
        [str(r["fold"]) for r in d["cv"]["folds"] if r["tumor_sensitivity"] == 1.0 and r["tumor_specificity"] == 1.0]
        if "folds" in d["cv"]
        else []
    )
    lines += [
        "### LEAKAGE CHECK (L8)",
        f"4-class accuracy is below 0.99 on every set under every rule (highest "
        f"{num(max(a for v in flags['classifier_accuracy'].values() for a in v.values()))}), so the stop and the official-test paragraph of the task "
        "are not triggered. The **derived binary** accuracy (tumor vs no tumor, primary rule) is above 0.99: "
        + ", ".join(f"{F.SET_NAME[s]} {num(v['threshold'])}" for s, v in acc.items())
        + " (`p3_final_checks.json` → red_flags). What was checked:",
        f"- Overlap with training: dev ↔ internal-test duplicate edges: exact {inner['exact']['edges_dev_internal_test']}, NCC raw "
        f"{inner['ncc_raw']['edges_dev_internal_test']}, NCC cropped {inner['ncc_crop']['edges_dev_internal_test']}, tier-2 "
        f"{inner['tier2']['edges_dev_internal_test']}; clean-list edges to official train: clean-t1 {edges['clean_lists']['clean_t1_edges_to_official_train']}, "
        f"clean-t2 {edges['clean_lists']['clean_t2_edges_total']} (`p2_splits.json` → edge_level_audit); no test table holds a dev id "
        "(`p3_final_checks.json` → sets). The official set has near-duplicates by release (above).",
        f"- Source confound (the likely reason, not proven): the no-tumor class comes from a different source. On internal-test an 8×8 thumbnail "
        f"probe already reaches sensitivity / specificity {num(thumb['tumor_sensitivity']['point'])} / {num(thumb['tumor_specificity']['point'])} "
        f"and the small CNN {num(small['tumor_sensitivity']['point'])} / {num(small['tumor_specificity']['point'])}. So tumor-vs-no-tumor is "
        "partly separable from coarse appearance, and the binary figures must not be read as clinical detection performance. No external "
        "test has been run (optional P8).",
        "- The resolution cue was tested in one direction (counterfactual above): lowering a tumor image's resolution flips no tumor call.",
    ]
    if cv_perfect:
        lines.append(
            f"- Earlier tasks applied L8 to 4-class accuracy only; CV folds {', '.join(cv_perfect)} had tumor sensitivity and specificity "
            "of 1.0 on validation (`p3_cv5_resnet50.json`) without a paragraph. Flagged for the Director."
        )
    lines += [
        "",
        "### Disclosure for the report (A15)",
        "The pre-registered threshold rule (highest t with val sensitivity ≥ 0.98) contradicted its own purpose on validation: it missed more "
        "tumors than plain argmax. It was corrected to P(tumor) ≥ 0.5 on validation evidence, before any P3 model was evaluated on a test "
        "set. On every test set the corrected rule gives the same predictions as plain argmax (table above), so the correction changes no "
        "test number relative to argmax; the literal pre-registered rule is reported beside it.",
        "",
        "### Self-checks — `reports/metrics/p3_final_checks.json`, `reports/metrics/p3_preflight.json`",
        f"- Test-set log: {checks['test_log']['n_rows']} rows for this task, {checks['test_log']['duplicates']} duplicates "
        f"({checks['test_log']['rows_of_earlier_audit_probes']} earlier P1/P2 audit rows unchanged): "
        + "; ".join(checks["test_log"]["pairs"])
        + ".",
        f"- Every metric of the 18 run JSONs recomputed from its parquet "
        f"({sum(r['numbers_recomputed'] for r in checks['runs'])} numbers, plus {checks['counterfactual_numbers_recomputed']} counterfactual numbers), "
        "headline values also with scikit-learn.",
        f"- T = {checks['fitted_on_val']['temperature']:.6f} and thresholds {checks['fitted_on_val']['thresholds']} read from models/{F.CLS_RUN} "
        f"(written before the first --final run at {checks['fitted_on_val']['first_final_run']}); nothing fitted on test.",
        "- Rows per table (dev ids in all: 0): "
        + "; ".join(f"{k} {v['rows']}" for k, v in checks["sets"].items())
        + ".",
        f"- All 18 --final runs from a clean tree at {sorted({r['git_hash'] for r in checks['runs']})}.",
    ]
    return "\n".join(lines)


def experiment_rows(d: dict) -> str:
    date = _rec("p3_final_checks.json")["timestamp"][:10]
    ev, plane = d["evals"], d["plane"]["sections"]

    def row(*cells: str) -> str:
        return "| " + " | ".join(cells) + " |"

    def f1(run: str, split: str, rule: str = "argmax") -> str:
        return ci(_m(f"{run}_{split}.json")["rules"][rule]["overall"]["ci95"]["macro_f1"])

    lines = [
        row(
            f"{F.CLS_RUN} · --final ×4",
            date,
            F.CLS_RUN,
            "`btmri.eval --final`, primary rule A15 (argmax, t_rule beside it); counterfactual on internal-test",
            f"macro-F1 {ci(d['val_a15']['rules']['threshold']['overall']['ci95']['macro_f1'])}",
            f"macro-F1 {f1(F.CLS_RUN, 'official', 'threshold')} (leakage-affected)",
            f"macro-F1 {f1(F.CLS_RUN, 'clean_t1', 'threshold')}",
            f"`reports/metrics/{F.CLS_RUN}_<set>.json`, `p3_eval_<set>.json`",
            f"**internal-test (headline) macro-F1 {f1(F.CLS_RUN, 'internal_test', 'threshold')}**, tumor sens "
            f"{num(ev['internal_test']['rules']['threshold']['overall']['panel']['binary_tumor']['sensitivity'])}",
        ),
        row(
            f"{F.PLN_RUN} · --final ×4",
            date,
            F.PLN_RUN,
            "`btmri.eval --final`, argmax",
            "see P3-PLN-002",
            f"accuracy {num(plane['official']['overall']['accuracy'])} (leakage-affected)",
            f"accuracy {num(plane['clean_t1']['overall']['accuracy'])}",
            "`reports/metrics/p3_plane_eval.json`",
            f"internal-test accuracy {num(plane['internal_test']['overall']['accuracy'])}",
        ),
    ]
    for run, rung in F.LADDER:
        lines.append(
            row(
                f"{run} · --final ×2",
                date,
                rung,
                "`btmri.eval --final`, argmax",
                f"macro-F1 {f1(run, 'val')}",
                f"macro-F1 {f1(run, 'official')} (leakage-affected)",
                "—",
                f"`reports/metrics/{run}_<set>.json`",
                f"internal-test macro-F1 {f1(run, 'internal_test')}",
            )
        )
    for rep, what, name in (
        ("P3-REP-013", "`apply_a15` (threshold.json, status final)", "p3_threshold.json"),
        ("P3-REP-014", "`preflight`", "p3_preflight.json"),
        ("P3-REP-011 (regenerated)", "`plane_report` test sections", "p3_plane_eval.json"),
        ("P3-REP-015..018", "`final_report` per-set summaries", "p3_eval_<set>.json"),
        ("P3-REP-019", "`final_report` baseline vs final", "p3_baseline_vs_final.json"),
        ("P3-REP-020", "`final_report` shortcut checks", "p3_shortcut_checks.json"),
        ("P3-REP-021", "`final_checks`", "p3_final_checks.json"),
    ):
        lines.append(row(rep, date, "— (no fit)", what, "—", "—", "—", f"`reports/metrics/{name}`", "no model scored"))
    return "\n".join(lines)


def _between(text: str, begin: str, end: str, body: str) -> str:
    head, rest = text.split(begin, 1)
    return head + begin + "\n" + body + "\n" + end + rest.split(end, 1)[1]


def main() -> None:
    d = collect()
    log = PHASE_DOCS / "PHASE_3_LOG.md"
    text = log.read_text()
    if BEGIN not in text:
        text += f"\n{BEGIN}\n{END}\n"
    log.write_text(_between(text, BEGIN, END, log_section(d)))
    exp = DOCS / "03_EXPERIMENTS.md"
    text = exp.read_text()
    if EXP_BEGIN not in text:  # new rows go at the end of the P3 table, before the P4 heading
        head, rest = text.split("\n## P4", 1)
        text = head.rstrip("\n") + f"\n\n{EXP_BEGIN}\n{EXP_END}\n\n## P4" + rest
    header = "| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |\n|---|---|---|---|---|---|---|---|---|\n"
    exp.write_text(
        _between(
            text,
            EXP_BEGIN,
            EXP_END,
            "**P3.6 final evaluations (clean-t1 in the test-clean column)**\n\n" + header + experiment_rows(d),
        )
    )
    print("->", repo_path(log), "and", repo_path(exp))


if __name__ == "__main__":
    main()
