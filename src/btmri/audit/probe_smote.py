"""P1.6 step 5: SMOTE / ADASYN / class_weight / none on the binary file-metadata probe (D-003 rule 2, D-008). Run P1-PRB-014.
``python -m btmri.audit.probe_smote`` -> reports/metrics/p1_probe_smote.json + reports/figures/p1_probe_smote_before_after.png

DEMONSTRATION of a VALID use of oversampling: rows of a TABLE of probe features (feature set (a)), inside training folds only.
SMOTE (Synthetic Minority Over-sampling) invents new minority rows by interpolating between a minority row and one of its
k nearest minority neighbours; ADASYN does the same but makes more rows where the minority is hardest to separate.
Never applied to images (D-008: interpolating two MRIs makes an anatomically impossible 'ghost').
Mechanics: an imblearn Pipeline [impute+scale+one-hot -> sampler -> classifier]. imblearn applies the sampler only inside
``fit`` and skips it in ``predict``/``transform``, so validation folds are never touched; we assert that explicitly.
Caveat (stated, not fixed): SMOTE interpolates the one-hot column of jpeg_subsampling, producing fractional values; SMOTE-NC
would respect categoricals but is outside the brief. For HGB the demo uses the same imputed+scaled input as LR so that
the four methods differ only in the resampling step.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from btmri.audit.probe_features import numeric_and_categorical
from btmri.audit.probes import MODEL_NAMES, SEED, load_inputs, summarize, task_metrics
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-PRB-014"
METHODS = ("none", "class_weight", "smote", "adasyn")
METHOD_LABEL = {
    "none": "none",
    "class_weight": 'class_weight="balanced"',
    "smote": "SMOTE (k=5)",
    "adasyn": "ADASYN (n=5)",
}
COLORS = {
    "none": "#000000",
    "class_weight": "#0072B2",
    "smote": "#E69F00",
    "adasyn": "#009E73",
}  # Okabe-Ito, fixed order
TITLE = "SMOTE / ADASYN demo — valid use: tabular probe features, training folds only — never on images (D-008)"


def make_prep(X: pd.DataFrame) -> ColumnTransformer:
    """Impute (median) + standardize numerics, one-hot the categorical: the 'imputation+scaling+encoding' before the sampler."""
    num, cat = numeric_and_categorical("a", X)
    parts = [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return ColumnTransformer(parts, sparse_threshold=0.0)


def make_sampler(method: str):
    """Sampler object (or 'passthrough') for a method name."""
    return {
        "none": "passthrough",
        "class_weight": "passthrough",
        "smote": SMOTE(k_neighbors=5, random_state=SEED),
        "adasyn": ADASYN(n_neighbors=5, random_state=SEED),
    }[method]


def make_demo_pipeline(model: str, method: str, X: pd.DataFrame) -> ImbPipeline:
    """imblearn Pipeline [prep -> sampler -> clf]; class_weight is 'balanced' only for the class_weight method."""
    cw = "balanced" if method == "class_weight" else None
    clf = (
        LogisticRegression(max_iter=5000, class_weight=cw)
        if model == "lr"
        else HistGradientBoostingClassifier(random_state=SEED, class_weight=cw)
    )
    return ImbPipeline([("prep", make_prep(X)), ("sampler", make_sampler(method)), ("clf", clf)])


def assert_validation_untouched(pipe: ImbPipeline, X_val: pd.DataFrame, y_val: np.ndarray) -> None:
    """The sampler must not change the validation part: prep and predict keep the number of rows."""
    assert pipe.named_steps["prep"].transform(X_val).shape[0] == len(X_val), "validation matrix changed size"
    # imblearn skips the sampler at predict time: one prediction per validation row, no more, no fewer
    assert pipe.predict_proba(X_val).shape[0] == len(y_val) == len(X_val), "sampler altered the validation rows"


def counts(y: np.ndarray) -> dict[str, int]:
    return {"no_tumor": int((y == 0).sum()), "tumor": int((y == 1).sum())}


def fold0_before_after(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray) -> dict:
    """Class counts of the fold-0 TRAINING data before and after each sampler (fit_resample after the prep, train rows only)."""
    prep = make_prep(X).fit(X.iloc[tr])
    Z = prep.transform(X.iloc[tr])
    out = {"before": counts(y[tr])}
    for m in ("smote", "adasyn"):
        _, ys = make_sampler(m).fit_resample(Z, y[tr])
        out[m] = counts(ys)
    return out


def run_demo(d: dict) -> dict:
    """4 methods x 2 models on the same E1 grouped folds. Returns per-method summaries and the fold-0 counts."""
    X = d["feats"]["a"].iloc[d["tr"]].reset_index(drop=True)
    y = d["y"]["binary"][d["tr"]]
    res = {}
    for model in ("lr", "hgb"):
        for method in METHODS:
            pf, val_sizes = [], []
            for tr, va in d["folds"]:
                pipe = make_demo_pipeline(model, method, X).fit(X.iloc[tr], y[tr])
                assert_validation_untouched(pipe, X.iloc[va], y[va])
                pf.append(task_metrics(y[va], pipe.predict_proba(X.iloc[va]), pipe.classes_, "binary"))
                val_sizes.append({"n_val": int(len(va)), "val_counts": counts(y[va])})
            res[f"{model}-{method}"] = {
                "model": model,
                "method": method,
                "per_fold": pf,
                "validation_folds_unchanged": val_sizes,
                **summarize(pf),
            }
    return {"results": res, "fold0_train_counts": fold0_before_after(X, y, d["folds"][0][0])}


def figure(demo: dict, out) -> None:
    """Left: fold-0 training class counts before/after SMOTE and ADASYN. Right: balanced accuracy by method and model."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.5, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    c0 = demo["fold0_train_counts"]
    stages = [
        ("before", "before (fold-0 train)", "#999999"),
        ("smote", "after SMOTE", COLORS["smote"]),
        ("adasyn", "after ADASYN", COLORS["adasyn"]),
    ]
    w, xs = 0.26, np.arange(2)
    for k, (key, lab, col) in enumerate(stages):
        v = [c0[key]["no_tumor"], c0[key]["tumor"]]
        bars = a.bar(xs + (k - 1) * w, v, w, label=lab, color=col)
        for r, val in zip(bars, v):
            a.text(r.get_x() + r.get_width() / 2, val + 40, str(val), ha="center", fontsize=9)
    a.set_xticks(xs, ["no-tumor (minority)", "tumor (majority)"])
    a.set_ylabel("training images in fold 0 (count)")
    a.set_xlabel("binary class")
    a.set_title("class counts in fold-0 training data (oversampling touches training rows only)", fontsize=11)
    a.set_ylim(0, max(c0["before"].values()) * 1.3)
    a.legend(loc="upper center", ncol=3, fontsize=9)
    res = demo["results"]
    xs2 = np.arange(2)
    lo = min(res[k]["mean"]["balanced_accuracy"] - res[k]["std"]["balanced_accuracy"] for k in res)
    lo_txt = lo - 0.0095  # value labels sit in a row below the dots, clear of the error bars
    for k, method in enumerate(METHODS):
        m = [res[f"{mod}-{method}"]["mean"]["balanced_accuracy"] for mod in ("lr", "hgb")]
        s = [res[f"{mod}-{method}"]["std"]["balanced_accuracy"] for mod in ("lr", "hgb")]
        x = xs2 + (k - 1.5) * 0.17
        b.errorbar(x, m, yerr=s, fmt="o", capsize=3, ms=8, color=COLORS[method], label=METHOD_LABEL[method])
        for xi, mi in zip(x, m):
            b.text(xi, lo_txt, f"{mi:.4f}", ha="center", fontsize=8, rotation=90, va="bottom", color="#444444")
    b.set_ylim(lo - 0.0105, 1.0 + 0.002)
    b.set_xticks(xs2, [MODEL_NAMES["lr"], MODEL_NAMES["hgb"]])
    b.set_ylabel("balanced accuracy (CV mean ± std over 5 grouped folds)")
    b.set_xlabel("model (binary file-metadata probe, feature set a); zoomed y-axis, dots not bars")
    b.set_title("balanced accuracy by resampling method", fontsize=11)
    b.legend(loc="center right", fontsize=9)
    fig.suptitle(TITLE, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    d = load_inputs(cfg)
    demo = run_demo(d)
    fig = repo_path("reports/figures/p1_probe_smote_before_after.png")
    figure(demo, fig)
    res = demo["results"]
    # sensitivity = tumor recall, specificity = no-tumor recall
    metrics = {
        "label": TITLE,
        "task": "binary (tumor vs no-tumor)",
        "feature_set": "a (file metadata)",
        "folds": "same E1 grouped folds as p1_probe_cv.json",
        "methods": {m: METHOD_LABEL[m] for m in METHODS},
        "smote_k_neighbors": 5,
        "adasyn_n_neighbors": 5,
        "random_state": SEED,
        "fold0_train_counts": demo["fold0_train_counts"],
        "results": res,
        "validation_untouched_assertion": "passed for every fold, model and method (transform/predict row counts == validation size; validation_folds_unchanged lists sizes and class counts)",
        "caveats": [
            "SMOTE/ADASYN interpolate the one-hot jpeg_subsampling columns (fractional values); SMOTE-NC not used",
            "HGB in this demo receives the imputed+standardized matrix so the four methods differ only in resampling (its main-probe NaN-native numbers can differ slightly)",
            "binary balanced accuracy is ~0.997 for every method: the probe is near-saturated, so the demo shows the mechanics, not a performance gain",
        ],
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_probe_smote.json",
        run_id=RUN_ID,
        phase=1,
        task="PRB",
        cfg=cfg,
        metrics=metrics,
        split="official train (grouped 5-fold CV, E1)",
        artifacts=["reports/figures/p1_probe_smote_before_after.png"],
    )
    print("fold-0 train counts:", demo["fold0_train_counts"])
    for k, v in res.items():
        print(
            f"{k:18s} bal-acc {v['mean']['balanced_accuracy']:.4f}+-{v['std']['balanced_accuracy']:.4f} sens {v['mean']['sensitivity']:.4f} spec {v['mean']['specificity']:.4f}"
        )


if __name__ == "__main__":
    main()
