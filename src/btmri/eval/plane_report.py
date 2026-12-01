"""Plane classifier report (D-014, D-019): ``reports/metrics/p3_plane_eval.json`` and one confusion-matrix figure per split.

``python -m btmri.eval.plane_report --run-id <PLN run> --splits val``  (P3.6 adds the test splits after their --final evaluations)

Nothing is scored here: sections are copied from ``<run>_<split>.json`` written by ``btmri.eval``. A section that already exists in
the JSON must come out identical when it is regenerated.
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from btmri.data.splits import load_folds  # noqa: E402
from btmri.eval import comparison_report as cr  # noqa: E402
from btmri.eval.gate import SPLITS  # noqa: E402
from btmri.train.data import build_data  # noqa: E402
from btmri.utils.metrics_io import json_safe, write_metrics_json  # noqa: E402
from btmri.utils.paths import FIGURES, METRICS, MODELS, REPORTS  # noqa: E402

REP_ID = "P3-REP-011"
NAME = "p3_plane_eval.json"
PLANE_NAMES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}


def loader_checks(cfg: dict) -> dict:
    """What the trainer of this run reads: no noisy-label image, dev rows only (so no test or excluded id)."""
    data = build_data(cfg, int(cfg["fold"]))
    folds = load_folds().set_index("basename")
    names = {"train": data.train_ds.basenames, "val": data.val_ds.basenames}
    out = {}
    for split, ids in names.items():
        stray = set(ids) - set(folds.index)
        noisy = int(folds.loc[[i for i in ids if i not in stray], "plane_label_noisy"].astype(bool).sum())
        if stray or noisy:
            raise ValueError(f"{split} loader: {len(stray)} non-dev ids, {noisy} plane_label_noisy images")
        out[split] = {"n": len(ids), "non_dev_ids": 0, "plane_label_noisy": 0}
    if set(names["train"]) & set(names["val"]):
        raise ValueError("train and val loaders overlap")
    return out


def training_summary(run_id: str) -> dict:
    fit = json.loads((METRICS / f"{run_id}.json").read_text())
    hist = json.loads((METRICS / f"{run_id}_history.json").read_text())["metrics"]["history"]
    m = fit["metrics"]
    finite = all(math.isfinite(v) for h in hist for v in h.values() if isinstance(v, float))
    if fit["git_dirty"] or not finite:
        raise ValueError(f"{run_id}: dirty tree or non-finite history")
    return {
        "model": m["model"]["name"],
        "n_train": m["n_train"],
        "n_train_dropped_plane_noisy": m["n_train_dropped_plane_noisy"],
        "train_class_counts": m["train_class_counts"],
        "best_epoch": m["best_epoch"],
        "early_stop_epoch": m["early_stop_epoch"],
        "epochs_run": m["epochs_run"],
        "max_epochs": m["max_epochs"],
        "train_eval_no_aug_macro_f1": m["train_eval_no_augmentation"]["macro_f1"],
        "train_minus_val_macro_f1": m["train_minus_val_macro_f1"],
        "git_hash": fit["git_hash"],
        "git_dirty": fit["git_dirty"],
        "history_finite": finite,
    }


def section(run_id: str, split: str) -> dict:
    """One split of p3_plane_eval.json."""
    ev = json.loads((METRICS / f"{run_id}_{split}.json").read_text())
    m = ev["metrics"]
    res = m["rules"]["argmax"]["overall"]
    pred = pd.read_parquet(REPORTS / "predictions" / f"{run_id}_{split}.parquet")
    recomputed = float(f1_score(pred["true_label"], pred["pred_argmax"], labels=m["class_order"], average="macro"))
    diff = abs(recomputed - res["panel"]["macro_f1"])
    if ev["git_dirty"] or diff > 1e-9 or m["task"] != "plane":
        raise ValueError(f"{run_id} {split}: failed a check (dirty={ev['git_dirty']}, macro-F1 diff {diff})")
    return {
        "source_json": f"reports/metrics/{run_id}_{split}.json",
        "split_label": m["split_label"],
        "class_order": m["class_order"],
        "cluster_col": m["cluster_col"],
        "n": res["n"],
        "n_clusters": res["n_clusters"],
        "overall": res["panel"],
        "ci95": res["ci95"],
        "per_plane": m["plane"]["per_plane"],
        "per_tumor_class": m["plane"]["per_tumor_class"],
        "label_noisy": m["plane"]["label_noisy"],
        "n_errors": int((pred["true_label"] != pred["pred_argmax"]).sum()),
        "checks": {
            "parquet_rows": int(len(pred)),
            "macro_f1_recomputed_abs_diff": diff,
            "git_dirty": ev["git_dirty"],
            "reproduces_saved_val": m.get("reproduces_saved_val"),
        },
    }


def cm_figure(split: str, sec: dict) -> str:
    """Counts and row-normalized confusion matrix (single-hue sequential colour scale)."""
    order = sec["class_order"]
    counts = np.array(sec["overall"]["confusion_matrix"], float)
    share = np.array(sec["overall"]["confusion_matrix_row_normalized"], float)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, values, title, fmt, vmax, unit in (
        (axes[0], counts, "counts", "{:.0f}", counts.max(), "images (count)"),
        (axes[1], share, "row-normalized", "{:.3f}", 1.0, "share of the true plane (0–1)"),
    ):
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(len(order)):
            for j in range(len(order)):
                ax.text(
                    j,
                    i,
                    fmt.format(values[i, j]),
                    ha="center",
                    va="center",
                    color="white" if values[i, j] > vmax / 2 else "#222222",
                )
        ticks = [PLANE_NAMES[c] for c in order]
        ax.set_xticks(range(len(order)), ticks)
        ax.set_yticks(range(len(order)), ticks)
        ax.set_xlabel("predicted plane")
        ax.set_ylabel("true plane (filename code)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=unit, shrink=0.85)
    label = "fold-0 validation" if split == "val" else sec["split_label"]
    fig.suptitle(f"Plane classifier, {label} (n = {sec['n']}, accuracy {sec['overall']['accuracy']:.4f})")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"p3_plane_cm_{split}.png", dpi=160)
    plt.close(fig)
    return f"reports/figures/p3_plane_cm_{split}.png"


def report(run_id: str, splits: list[str]) -> dict:
    cfg = yaml.safe_load((MODELS / run_id / "config.yaml").read_text())
    if cfg["task"] != "plane":
        raise ValueError(f"{run_id} is not a plane run")
    path = METRICS / NAME
    old = json.loads(path.read_text())["metrics"] if path.exists() else {}
    if old and old["model_run_id"] != run_id:
        raise ValueError(f"{NAME} belongs to {old['model_run_id']}, not {run_id}")
    out = {
        "model_run_id": run_id,
        "task": "plane",
        "decision_rule": "argmax",
        "training": training_summary(run_id),
        "loader_checks": loader_checks(cfg),
        "red_flag_note": "plane accuracy is exempt from the >= 99% rule (CLAUDE.md L8); per-class checks are in each section",
        "sections": dict(old.get("sections", {})),
    }
    artifacts = [f"reports/metrics/{NAME}"]
    for split in splits:
        sec = json.loads(json.dumps(json_safe(section(run_id, split))))
        if split in out["sections"] and out["sections"][split] != sec:
            raise AssertionError(f"{NAME}: regenerated {split} section differs from the existing one; nothing written")
        out["sections"][split] = sec
        artifacts += [sec["source_json"], cm_figure(split, sec)]
    write_metrics_json(
        path,
        run_id=REP_ID,
        phase=3,
        task="REP",
        cfg=cr.comparison_config({"report": "plane_eval", "run_id_model": run_id, "splits": list(out["sections"])}),
        metrics=out,
        artifacts=artifacts,
        split=", ".join(out["sections"]),
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"], choices=SPLITS)
    a = ap.parse_args(argv)
    out = report(a.run_id, a.splits)
    for split in a.splits:
        s = out["sections"][split]
        print(
            f"{split}: n={s['n']} accuracy {s['overall']['accuracy']:.4f} macro-F1 {s['overall']['macro_f1']:.4f} errors {s['n_errors']} "
            f"noisy {s['label_noisy']['n']}"
        )
        print("  per plane:", {k: round(v["accuracy"], 4) for k, v in s["per_plane"].items()})
        print("  per tumor class:", {k: round(v["accuracy"], 4) for k, v in s["per_tumor_class"].items()})


if __name__ == "__main__":
    main()
