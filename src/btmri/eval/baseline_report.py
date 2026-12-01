"""Collect the fold-0 baseline ladder into one JSON and one table (D-010, D-012).

``python -m btmri.eval.baseline_report --runs P3-BAS-001 ... P3-BAS-007``

Nothing is recomputed for reporting: numbers and CIs are copied from each run's ``<run_id>_val.json``. The script also re-derives
macro-F1 from every prediction parquet (independent scikit-learn code) and records row counts and git cleanliness as checks.
Output: reports/metrics/p3_baselines.json and the generated table between the ``p3-ladder`` markers of PHASE_3_LOG.md.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from sklearn.metrics import f1_score

from btmri.train.baselines import load_baseline_config
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import METRICS, PHASE_DOCS, REPORTS

RUN_ID = "P3-REP-001"
HEADLINE = ("macro_f1", "balanced_accuracy", "accuracy", "tumor_sensitivity", "tumor_specificity", "ece")
HEADERS = ("macro-F1", "balanced acc.", "accuracy", "tumor sens.", "tumor spec.", "ECE")
#: ladder rung -> model names that compete for it (several: the higher fold-0 val macro-F1 is the ladder row)
RUNGS = {
    "majority": ("majority",),
    "scale-only probe": ("scale_lr", "scale_hgb"),
    "8x8 thumbnail probe": ("thumb8_lr", "thumb8_hgb"),
    "logistic regression 32x32": ("logreg32",),
    "small CNN": ("small_cnn",),
}
#: reference rows from P2 (not run again, A14): (label, file, key path to the configs block, probe)
P2_REFS = (
    ("file-metadata probe", "p2_probe_cv.json", ("zeroed", "configs"), "i"),
    ("scale-only probe", "p2_probe_cv.json", ("a12", "configs"), "ref_scale"),
    ("8x8 thumbnail probe", "p2_probe_cv.json", ("zeroed", "configs"), "iii"),
)
REF_NOTE = "P2 dev 5-fold CV, reference only"
BEGIN, END = "<!-- p3-ladder:begin -->", "<!-- p3-ladder:end -->"


def _read(name: str) -> dict:
    return json.loads((METRICS / name).read_text())


def ladder_entry(run_id: str) -> dict:
    """One model: CIs from its val evaluation + independent checks."""
    fit, ev = _read(f"{run_id}.json"), _read(f"{run_id}_val.json")
    res = ev["metrics"]["rules"]["argmax"]["overall"]
    order = ev["metrics"]["class_order"]
    pred = pd.read_parquet(REPORTS / "predictions" / f"{run_id}_val.parquet")
    f1 = f1_score(pred["true_label"], pred["pred_argmax"], labels=order, average="macro")
    m = fit["metrics"]
    return {
        "run_id": run_id,
        "model": fit["config"]["model"]["name"],
        "json": f"reports/metrics/{run_id}_val.json",
        "n_train": m["n_train"],
        "n_val": res["n"],
        "n_clusters": res["n_clusters"],
        **{k: res["ci95"][k] for k in HEADLINE},
        "train_macro_f1": m["train"]["macro_f1"] if "train" in m else m["train_eval_no_augmentation"]["macro_f1"],
        "train_minus_val_macro_f1": m["train_minus_val_macro_f1"],
        "best_epoch": m.get("best_epoch"),
        "early_stop_epoch": m.get("early_stop_epoch"),
        "epochs_run": m.get("epochs_run"),
        "converged": m.get("converged"),
        "red_flag_val_accuracy_ge_99": bool(res["panel"]["accuracy"] >= 0.99),
        "checks": {
            "parquet_rows": int(len(pred)),
            "macro_f1_recomputed_abs_diff": abs(float(f1) - res["panel"]["macro_f1"]),
            "fit_json_git_dirty": fit["git_dirty"],
            "val_json_git_dirty": ev["git_dirty"],
            "reproduces_saved_val": ev["metrics"].get("reproduces_saved_val"),
        },
    }


def mark_ladder_rows(entries: list[dict]) -> list[dict]:
    """Order by rung and flag the row of each rung (higher val macro-F1 among its variants)."""
    out = []
    for rung, names in RUNGS.items():
        group = [e for e in entries if e["model"] in names]
        if len(group) != len(names):
            raise ValueError(f"rung {rung!r} needs exactly one run each of {names}; got {[e['model'] for e in group]}")
        best = max(group, key=lambda e: e["macro_f1"]["point"])
        out += [{**e, "rung": rung, "ladder_row": e is best} for e in group]
    return out


def reference_rows() -> list[dict]:
    rows = []
    for label, file, keys, probe in P2_REFS:
        block = _read(file)["metrics"]
        for k in keys:
            block = block[k]
        for est in ("lr", "hgb"):
            key = f"{probe}-4class-{est}"
            rows.append(
                {
                    "label": f"{label} ({est.upper()})",
                    "note": REF_NOTE,
                    "json": f"reports/metrics/{file}",
                    "json_path": ".".join(("metrics", *keys, key, "mean")),
                    "mean": block[key]["mean"],
                }
            )
    return rows


def _cell(r: dict) -> str:
    return f"{r['point']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]"


def table(entries: list[dict], refs: list[dict]) -> str:
    """Markdown tables, every number taken from p3_baselines.json."""
    lines = [
        "**Ladder, fold-0 val (argmax, 95% cluster-bootstrap CIs over split_group; * = ladder row of its rung)** — "
        "`reports/metrics/p3_baselines.json`",
        "",
        "| rung | model | run ID | " + " | ".join(HEADERS) + " | train macro-F1 |",
        "|" + "---|" * (len(HEADERS) + 4),
    ]
    for e in entries:
        lines.append(
            f"| {e['rung']} | {e['model']}{' *' if e['ladder_row'] else ''} | {e['run_id']} | "
            + " | ".join(_cell(e[k]) for k in HEADLINE)
            + f" | {e['train_macro_f1']:.4f} |"
        )
    lines += [
        "",
        f"**{REF_NOTE}** (4-class probes, class_weight balanced; means over 5 folds)",
        "",
        "| probe | macro-F1 | balanced acc. | accuracy | JSON path |",
        "|---|---|---|---|---|",
    ]
    for r in refs:
        m = r["mean"]
        lines.append(
            f"| {r['label']} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | {m['accuracy']:.4f} | "
            f"`{r['json']}` → {r['json_path']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args(argv)
    cfg = load_baseline_config("configs/baselines.yaml")
    entries = mark_ladder_rows([ladder_entry(r) for r in a.runs])
    refs = reference_rows()
    path = METRICS / "p3_baselines.json"
    write_metrics_json(
        path,
        run_id=RUN_ID,
        phase=3,
        task="REP",
        cfg=cfg,
        metrics={
            "decision_rule": "argmax",
            "fold": 0,
            "ladder": entries,
            "reference_rows": refs,
            "metadata_probe": "not run in P3 (A14); see reference_rows",
        },
        artifacts=["reports/metrics/p3_baselines.json"] + [e["json"] for e in entries],
        split="dev fold 0 validation",
    )
    text = table(entries, refs)
    log = PHASE_DOCS / "PHASE_3_LOG.md"
    body = log.read_text()
    if BEGIN not in body or END not in body:
        raise ValueError(f"{repo_path(log)}: add the markers {BEGIN} / {END} first")
    head, rest = body.split(BEGIN, 1)
    log.write_text(head + BEGIN + "\n" + text + "\n" + END + rest.split(END, 1)[1])
    print(text)
    for e in entries:
        print(e["run_id"], e["model"], e["checks"])


if __name__ == "__main__":
    main()
