"""P1.6 step 6: probe figures drawn from the saved JSON only (never recomputed here).
``python -m btmri.audit.probe_figures`` -> reports/figures/p1_probe_results.png and p1_probe_importance.png

p1_probe_results: two panels (binary, 4-class). For each feature set x model: grouped-CV balanced accuracy (mean, error bar =
std over 5 folds) next to the official-test balanced accuracy (E2 audit, "paper-comparable, leakage-affected").
Dashed line = analytic chance; dotted line = the published header-only probe on ANOTHER corpus (Nickparvar), context only.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from btmri.audit.probe_features import FEATURE_SETS
from btmri.audit.probes import CHANCE, CV_JSON, MODEL_NAMES, MODELS, PUBLISHED_REFERENCE, TEST_JSON, key_str
from btmri.utils.metrics_io import load_config, repo_path

C_CV, C_TEST = "#0072B2", "#D55E00"  # Okabe-Ito blue / vermillion (fixed: CV vs official test)
TASK_TITLE = {"binary": "binary: tumor vs no-tumor", "4class": "4-class: glioma / meningioma / pituitary / no-tumor"}


def load(name: str, cfg: dict) -> dict:
    return json.loads((repo_path(cfg["paths"]["metrics_dir"]) / name).read_text())["metrics"]


def results_figure(cv: dict, test: dict, out) -> None:
    runs = {r["config"]: r for r in test["runs"]}
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    xs = np.arange(len(FEATURE_SETS) * len(MODELS))
    labels = [f"({fs})\n{'LR' if m == 'lr' else 'HGB'}" for fs in FEATURE_SETS for m in MODELS]
    for ax, task in zip(axes, ("binary", "4class")):
        cvm, cvs, tst = [], [], []
        for fs in FEATURE_SETS:
            for m in MODELS:
                k = key_str(fs, task, m)
                cvm.append(cv["configs"][k]["mean"]["balanced_accuracy"])
                cvs.append(cv["configs"][k]["std"]["balanced_accuracy"])
                tst.append(runs[k]["metrics"]["balanced_accuracy"])
        w = 0.38
        b1 = ax.bar(xs - w / 2, cvm, w, yerr=cvs, capsize=3, color=C_CV, label="grouped 5-fold CV (mean ± std)")
        b2 = ax.bar(
            xs + w / 2, tst, w, color=C_TEST, label="official test (E2 audit; paper-comparable, leakage-affected)"
        )
        for bars in (b1, b2):
            for r in bars:
                ax.text(
                    r.get_x() + r.get_width() / 2,
                    r.get_height() + 0.012,
                    f"{r.get_height():.2f}",
                    ha="center",
                    fontsize=8,
                    bbox={"fc": "white", "ec": "none", "pad": 0.5, "alpha": 0.85},
                )
        ax.axhline(CHANCE[task], color="#555555", ls="--", lw=1.2, label=f"chance ({CHANCE[task]:.2f})")
        ref = PUBLISHED_REFERENCE["balanced_accuracy"][task]
        ax.axhline(ref, color="#000000", ls=":", lw=1.4, label=f"published header-only probe, OTHER corpus ({ref:.3f})")
        ax.set_xticks(xs, labels)
        ax.set_xlabel("feature set × model  [(a) file metadata, (b) + intensity, (c) 8×8 thumbnail]")
        ax.set_title(TASK_TITLE[task], fontsize=11)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("balanced accuracy (mean recall per class)")
    uniq: dict[str, object] = {}
    for ax in axes:  # one legend; the panels differ only in chance / reference lines
        for h, lab in zip(*ax.get_legend_handles_labels()):
            uniq.setdefault(lab, h)
    fig.legend(list(uniq.values()), list(uniq.keys()), loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(
        "Shortcut probes on raw BRISC images: non-anatomical features alone predict the label "
        "(LR = logistic regression, HGB = HistGradientBoosting)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def importance_figure(cv: dict, out) -> None:
    keys = [key_str(fs, task, "hgb") for task in ("binary", "4class") for fs in ("a", "b")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    for ax, k in zip(axes.ravel(), keys):
        imp = cv["permutation_importance"][k]
        names = imp["top10"][::-1]
        vals = [imp["all"][n]["mean_drop"] for n in names]
        errs = [imp["all"][n]["std_over_folds"] for n in names]
        ax.barh(names, vals, xerr=errs, color=C_CV, capsize=2)
        fs, task, _ = k.split("-")
        ax.set_title(f"HGB, feature set ({fs}), {task}", fontsize=10)
        ax.set_xlabel("drop in balanced accuracy when shuffled (mean ± std over folds)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(
        "Permutation importance of the probe features (top 10; HistGradientBoosting; computed on validation folds only)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    cv, test = load(CV_JSON, cfg), load(TEST_JSON, cfg)
    results_figure(cv, test, repo_path("reports/figures/p1_probe_results.png"))
    importance_figure(cv, repo_path("reports/figures/p1_probe_importance.png"))
    print("wrote reports/figures/p1_probe_results.png, p1_probe_importance.png")


if __name__ == "__main__":
    main()
