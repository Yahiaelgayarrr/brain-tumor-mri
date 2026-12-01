"""P1.6 docs generator: turns the probe JSONs into markdown tables and splices them into the docs (CLAUDE.md §7: no hand-typed numbers).
``python -m btmri.audit.probe_docs`` rewrites ONLY the generated blocks (idempotent):

* docs/04_DATA_AUDIT.md   §6 (SMOTE/ADASYN demo block) and §7 (tables, between ``<!-- p1.6-probes:start/end -->``);
* docs/03_EXPERIMENTS.md  P1 rows (rows whose ID starts with P1-PRB- are replaced) and the 12 test-set-log rows.

Interpretation prose is written by hand in the docs OUTSIDE the generated markers and contains no numbers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from btmri.audit.probe_features import FEATURE_SET_NAMES, FEATURE_SETS, TASKS
from btmri.audit.probe_smote import METHOD_LABEL, METHODS
from btmri.audit.probes import (
    CHANCE,
    CV_JSON,
    CV_RUN_ID,
    MODEL_NAMES,
    MODELS,
    PUBLISHED_REFERENCE,
    TEST_JSON,
    config_keys,
    key_str,
)
from btmri.utils.metrics_io import load_config, repo_path

START, END = "<!-- p1.6-probes:start -->", "<!-- p1.6-probes:end -->"
S_START, S_END = "<!-- p1.6-smote:start -->", "<!-- p1.6-smote:end -->"
TASK_LABEL = {"binary": "binary", "4class": "4-class"}
CV_P, TEST_P, SMOTE_P = (
    f"reports/metrics/{CV_JSON}",
    f"reports/metrics/{TEST_JSON}",
    "reports/metrics/p1_probe_smote.json",
)


def pm(mean: float, std: float, nd: int = 3) -> str:
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def fv(v: float | None, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def load_all(cfg: dict) -> tuple[dict, dict, dict]:
    d = repo_path(cfg["paths"]["metrics_dir"])
    return tuple(json.loads((d / n).read_text()) for n in (CV_JSON, TEST_JSON, "p1_probe_smote.json"))  # type: ignore[return-value]


def probe_label(fs: str, m: str) -> str:
    return f"{FEATURE_SET_NAMES[fs]} · {MODEL_NAMES[m]}"


def headline_table(cv: dict, test: dict) -> str:
    c, runs = cv["metrics"], {r["config"]: r for r in test["metrics"]["runs"]}
    rows = [
        "| Probe | binary: CV mean ± std | binary: official test | 4-class: CV mean ± std | 4-class: official test |",
        "|---|---|---|---|---|",
    ]
    for fs in FEATURE_SETS:
        for m in MODELS:
            cells = []
            for t in TASKS:
                k = key_str(fs, t, m)
                cells += [
                    pm(c["configs"][k]["mean"]["balanced_accuracy"], c["configs"][k]["std"]["balanced_accuracy"]),
                    f"{runs[k]['metrics']['balanced_accuracy']:.3f}",
                ]
            rows.append(f"| {probe_label(fs, m)} | " + " | ".join(cells) + " |")
    for strat in ("most_frequent", "stratified"):
        cells = []
        for t in TASKS:
            v = c["dummies"][t][strat]
            cells += [pm(v["mean"]["balanced_accuracy"], v["std"]["balanced_accuracy"]), "—"]
        rows.append(f"| Dummy `{strat}` (random_state 42) | " + " | ".join(cells) + " |")
    rows.append(
        f"| analytic chance | {CHANCE['binary']:.2f} | {CHANCE['binary']:.2f} | {CHANCE['4class']:.2f} | {CHANCE['4class']:.2f} |"
    )
    ls = c["label_shuffle"]
    rows.append(
        f"| label-shuffle sanity, (a) · LR, binary ({len(ls['repeats'])} shuffles of the whole pool) | {pm(ls['mean']['balanced_accuracy'], ls['std']['balanced_accuracy'])} | — | — | — |"
    )
    ref = PUBLISHED_REFERENCE["balanced_accuracy"]
    rows.append(
        f"| published header-only probe, OTHER corpus (Nickparvar; {PUBLISHED_REFERENCE['source']}) | {ref['binary']:.3f} | — | {ref['4class']:.3f} | — |"
    )
    return "\n".join(rows)


def panel_table(cv: dict, test: dict) -> str:
    c, runs = cv["metrics"], {r["config"]: r for r in test["metrics"]["runs"]}
    rows = [
        "| Probe | task | CV bal-acc | CV acc | CV macro-F1 | CV ROC-AUC | test bal-acc | test acc | test macro-F1 | test ROC-AUC | run (test) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for fs in FEATURE_SETS:
        for t in TASKS:
            for m in MODELS:
                k = key_str(fs, t, m)
                mn, sd, tm = c["configs"][k]["mean"], c["configs"][k]["std"], runs[k]["metrics"]
                rows.append(
                    f"| {probe_label(fs, m)} | {TASK_LABEL[t]} | "
                    + " | ".join(pm(mn[x], sd[x]) for x in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc"))
                    + " | "
                    + " | ".join(f"{tm[x]:.3f}" for x in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc"))
                    + f" | {runs[k]['run_id']} |"
                )
    return "\n".join(rows)


def subset_table(test: dict) -> str:
    rows = [
        "| Probe | task | all test | leaked (n) | non-leaked (n) | clean-t1 preview (n) |",
        "|---|---|---|---|---|---|",
    ]
    for r in test["metrics"]["runs"]:
        sub = lambda key: f"{fv(r[key]['balanced_accuracy'])} ({r[key]['n']})"  # noqa: E731
        rows.append(
            f"| {probe_label(r['feature_set'], r['model'])} | {TASK_LABEL[r['task']]} | {r['metrics']['balanced_accuracy']:.3f} ({r['n_test']}) | {sub('leaked')} | {sub('non_leaked')} | {sub('clean_t1_preview')} |"
        )
    return "\n".join(rows)


def recall_table(test: dict) -> str:
    rows = ["| Probe | task | gl | me | pi | no-tumor |", "|---|---|---|---|---|---|"]
    r0 = test["metrics"]["runs"][0]["per_source_class_n"]
    for r in test["metrics"]["runs"]:
        v = r["per_source_class_recall"]
        rows.append(
            f"| {probe_label(r['feature_set'], r['model'])} | {TASK_LABEL[r['task']]} | "
            + " | ".join(f"{v[k]:.3f}" for k in ("gl", "me", "pi", "no"))
            + " |"
        )
    rows.append(f"| _test images per class_ | | {r0['gl']} | {r0['me']} | {r0['pi']} | {r0['no']} |")
    return "\n".join(rows)


def importance_table(cv: dict) -> str:
    imp = cv["metrics"]["permutation_importance"]
    rows = [
        "| Probe (HGB) | task | top-10 features by drop in balanced accuracy when shuffled (mean over validation folds) |",
        "|---|---|---|",
    ]
    for fs in ("a", "b"):
        for t in TASKS:
            e = imp[key_str(fs, t, "hgb")]
            rows.append(
                f"| {FEATURE_SET_NAMES[fs]} | {TASK_LABEL[t]} | "
                + ", ".join(f"`{n}` ({e['all'][n]['mean_drop']:.3f})" for n in e["top10"])
                + " |"
            )
    return "\n".join(rows)


def key_readings(cv: dict, test: dict) -> str:
    c, runs = cv["metrics"], test["metrics"]["runs"]
    out = []
    for t in TASKS:
        cvv = [v["mean"]["balanced_accuracy"] for v in c["configs"].values() if v["task"] == t]
        tv = [r["metrics"]["balanced_accuracy"] for r in runs if r["task"] == t]
        out.append(
            f"- {TASK_LABEL[t]}: CV balanced accuracy {min(cvv):.3f}–{max(cvv):.3f} over the 6 probes; official test {min(tv):.3f}–{max(tv):.3f}; chance {CHANCE[t]:.2f}."
        )
    gap = max(
        runs, key=lambda r: c["configs"][r["config"]]["mean"]["balanced_accuracy"] - r["metrics"]["balanced_accuracy"]
    )
    out.append(
        f"- Largest CV-minus-test gap: {gap['config']} ({c['configs'][gap['config']]['mean']['balanced_accuracy']:.3f} CV vs {gap['metrics']['balanced_accuracy']:.3f} test)."
    )
    ls = c["label_shuffle"]
    out.append(
        f"- Label-shuffle sanity (binary, (a) · LR): {ls['mean']['balanced_accuracy']:.3f} ± {ls['std']['balanced_accuracy']:.3f} over {len(ls['repeats'])} shuffles (expected range {ls['expected_range'][0]}–{ls['expected_range'][1]})."
    )
    out.append(
        "- RED FLAGS (4-class balanced accuracy ≥ 0.80): "
        + (
            "; ".join(c["red_flags"] + test["metrics"]["red_flags"])
            if (c["red_flags"] or test["metrics"]["red_flags"])
            else "none"
        )
    )
    return "\n".join(out)


def section7(cv: dict, test: dict) -> str:
    n_pool, n_test = cv["metrics"]["design"]["n_training_pool"], cv["metrics"]["design"]["n_official_test"]
    return f"""{START}
_P1.6, runs {CV_RUN_ID} (`{CV_P}`) and P1-PRB-002…013 (`{TEST_P}`). Generated by `btmri.audit.probe_docs` from the JSON; do not edit by hand._

**Design.** 3 feature sets × 2 tasks × 2 models = 12 probes, each a scikit-learn Pipeline (imputer/scaler/encoder/model fitted on training rows only), `class_weight="balanced"`, metric = balanced accuracy. Grouped 5-fold CV inside official train (exception E1: `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, groups = `dup_cluster_t1`, stratified on the 4-class label, {n_pool} images after excluding the 4 train label-conflict images). One fit-on-train / score-on-official-test audit per probe (exception E2; {n_test} test images, the 2 test label-conflict images kept as released), labelled "paper-comparable, leakage-affected". Feature sets: (a) file metadata (width, height, aspect, log10 file bytes, is_L, channels, JPEG table count, JPEG quantization luma/chroma means, JPEG chroma subsampling); (b) (a) + global intensity summaries; (c) 8×8 grayscale thumbnail. `jpeg_qt_hash` is excluded (an encoder identifier).

**Balanced accuracy, 3 feature sets × 2 tasks × 2 models** (CV mean ± std over 5 folds | official test; source: `{CV_P}` → `metrics.configs.<probe>.mean/std.balanced_accuracy`, `{TEST_P}` → `metrics.runs[].metrics.balanced_accuracy`):

{headline_table(cv, test)}

**Full metric panel** (D-012: balanced accuracy, accuracy, macro-F1, ROC-AUC; binary ROC-AUC uses the tumor score, 4-class is macro one-vs-rest):

{panel_table(cv, test)}

**Official test split by leakage status** (balanced accuracy of the SAME single prediction set; leaked = the test image has a train image at NCC ≥ 0.98, `test_has_train_match_t1`; clean-t1 preview = its tier-1 cluster has no train image; no-tumor images are never leaked, so on the leaked subset only the tumor classes are present and balanced accuracy averages over those; source: `{TEST_P}` → `metrics.runs[].leaked / non_leaked / clean_t1_preview`):

{subset_table(test)}

**Recall per source class on the official test** (fraction of each folder class predicted correctly for the task; source: `{TEST_P}` → `metrics.runs[].per_source_class_recall`):

{recall_table(test)}

**Permutation importance** (HistGradientBoosting; drop in balanced accuracy when one feature is shuffled; validation folds only, 5 repeats, mean over folds; source: `{CV_P}` → `metrics.permutation_importance`):

{importance_table(cv)}

**Key readings (computed from the JSON):**
{key_readings(cv, test)}

![p1_probe_results](../reports/figures/p1_probe_results.png)

*Figure `reports/figures/p1_probe_results.png`: balanced accuracy of the 12 probes, grouped-CV mean (error bar = std over folds) next to the official-test audit, per task, with chance and the published other-corpus references.*

![p1_probe_importance](../reports/figures/p1_probe_importance.png)

*Figure `reports/figures/p1_probe_importance.png`: top-10 permutation importances of the HGB probes on feature sets (a) and (b), binary and 4-class.*
{END}"""


def smote_block(sm: dict) -> str:
    m = sm["metrics"]
    c0 = m["fold0_train_counts"]
    rows = [
        "| model | method | balanced accuracy | sensitivity (tumor) | specificity (no-tumor) |",
        "|---|---|---|---|---|",
    ]
    for model in MODELS:
        for method in METHODS:
            r = m["results"][f"{model}-{method}"]
            rows.append(
                f"| {MODEL_NAMES[model]} | {METHOD_LABEL[method]} | {pm(r['mean']['balanced_accuracy'], r['std']['balanced_accuracy'], 4)} | "
                f"{pm(r['mean']['sensitivity'], r['std']['sensitivity'], 4)} | {pm(r['mean']['specificity'], r['std']['specificity'], 4)} |"
            )
    return f"""{S_START}
- **SMOTE / ADASYN / class_weight / none — DEMONSTRATION on the binary file-metadata probe** (run P1-PRB-014; valid use: rows of a table of probe features, inside the training folds only, never on images — D-008). The same E1 grouped folds as the probes; imputation + scaling + encoding come first, then the sampler, inside an imblearn Pipeline (the sampler runs in `fit` only; the validation rows are unchanged, asserted for every fold). Fold-0 training class counts, no-tumor / tumor: before {c0["before"]["no_tumor"]} / {c0["before"]["tumor"]}; after SMOTE {c0["smote"]["no_tumor"]} / {c0["smote"]["tumor"]}; after ADASYN {c0["adasyn"]["no_tumor"]} / {c0["adasyn"]["tumor"]}. CV mean ± std over 5 folds (source: `{SMOTE_P}` → `metrics.results`):

{chr(10).join(rows)}

![p1_probe_smote_before_after](../reports/figures/p1_probe_smote_before_after.png)

*Figure `reports/figures/p1_probe_smote_before_after.png`: left, class counts in the fold-0 training data before and after SMOTE and ADASYN; right, balanced accuracy by method and model (zoomed axis).*
{S_END}"""


def splice_between(text: str, start: str, end: str, block: str) -> str:
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    assert pat.search(text), "markers missing"
    return pat.sub(lambda _m: block, text, count=1)


def update_audit(path: Path, cv: dict, test: dict, sm: dict) -> None:
    t = path.read_text()
    s7 = section7(cv, test)
    if START in t:
        t = splice_between(t, START, END, s7)
    else:
        i, j = t.index("## 7. Shortcut probe (source confound)"), t.index("## 8. Label sanity")
        t = t[:i] + "## 7. Shortcut probe (source confound)\n" + s7 + "\n\n" + t[j:]
    sb = smote_block(sm)
    if S_START in t:
        t = splice_between(t, S_START, S_END, sb)
    else:
        pat = re.compile(
            r"^- SMOTE/ADASYN on probe features \(tabular, inside training folds\): _TBD \(P1\.6\)_.*$", re.M
        )
        assert pat.search(t), "§6 TBD line not found"
        t = pat.sub(lambda _m: sb, t, count=1)
    path.write_text(t)


def exp_rows(cv: dict, test: dict, sm: dict) -> tuple[list[str], list[str]]:
    date = cv["timestamp"][:10]
    c = cv["metrics"]
    p1 = []
    run_of = {key_str(*k): rid for k, rid in zip(config_keys(), test["metrics"]["run_ids"])}
    for fs in FEATURE_SETS:
        for t in TASKS:
            for m in MODELS:
                k = key_str(fs, t, m)
                v = c["configs"][k]
                p1.append(
                    f"| {CV_RUN_ID} · {k} | {date} | {MODEL_NAMES[m]}, feature set ({fs}), {TASK_LABEL[t]}, class_weight balanced | grouped 5-fold CV (E1), seed 42 | "
                    f"bal-acc {pm(v['mean']['balanced_accuracy'], v['std']['balanced_accuracy'])} | see test log, run {run_of[k]} | — | `{CV_P}` | shortcut probe; chance {CHANCE[t]:.2f} |"
                )
    for t in TASKS:
        for strat in ("most_frequent", "stratified"):
            v = c["dummies"][t][strat]
            p1.append(
                f"| {CV_RUN_ID} · dummy-{t}-{strat} | {date} | DummyClassifier({strat}) | grouped 5-fold CV (E1) | bal-acc {pm(v['mean']['balanced_accuracy'], v['std']['balanced_accuracy'])} | — | — | `{CV_P}` | baseline at chance |"
            )
    ls = c["label_shuffle"]
    p1.append(
        f"| {CV_RUN_ID} · label-shuffle | {date} | LogisticRegression, (a), binary | whole-pool label permutation, {len(ls['repeats'])} repeats | bal-acc {pm(ls['mean']['balanced_accuracy'], ls['std']['balanced_accuracy'])} | — | — | `{CV_P}` | sanity: ≈ chance |"
    )
    for model in MODELS:
        for method in METHODS:
            r = sm["metrics"]["results"][f"{model}-{method}"]
            p1.append(
                f"| P1-PRB-014 · {model}-{method} | {sm['timestamp'][:10]} | {MODEL_NAMES[model]}, (a), binary, {METHOD_LABEL[method]} | grouped 5-fold CV (E1) | bal-acc {pm(r['mean']['balanced_accuracy'], r['std']['balanced_accuracy'], 4)} | — | — | `{SMOTE_P}` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |"
            )
    log = []
    for r in test["metrics"]["runs"]:
        log.append(
            f"| {test['timestamp'][:16].replace('T', ' ')} | {r['run_id']} | {r['config']} ({MODEL_NAMES[r['model']]}, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `{TEST_P}` → runs[{r['run_id']}]; bal-acc {r['metrics']['balanced_accuracy']:.3f} | Brief E2 (Sub-Director P1.6) |"
        )
    return p1, log


def update_experiments(path: Path, cv: dict, test: dict, sm: dict) -> None:
    p1, log = exp_rows(cv, test, sm)
    lines = path.read_text().split("\n")

    def patch(header_start: str, new_rows: list[str]) -> None:
        h = next(i for i, ln in enumerate(lines) if ln.startswith(header_start))
        j = h + 1
        while not lines[j].startswith("|"):
            j += 1
        j += 2  # skip the header and separator rows
        k = j
        while k < len(lines) and lines[k].startswith("|"):
            k += 1
        rows = [
            ln for ln in lines[j:k] if ln.replace("|", "").strip() and "P1-PRB-" not in ln
        ]  # drop blanks + our old rows
        lines[j:k] = rows + new_rows

    patch("## P1 — Audit and shortcut probes", p1)
    patch("## Test-set evaluation log", log)
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    cv, test, sm = load_all(cfg)
    update_audit(repo_path("docs/04_DATA_AUDIT.md"), cv, test, sm)
    update_experiments(repo_path("docs/03_EXPERIMENTS.md"), cv, test, sm)
    print("docs updated: 04_DATA_AUDIT §6/§7, 03_EXPERIMENTS P1 rows + test log")


if __name__ == "__main__":
    main()
