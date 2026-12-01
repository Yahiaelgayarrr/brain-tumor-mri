"""P1.6 shortcut probes: grouped CV (E1) and the one-shot official-test audit (E2).

    python -m btmri.audit.probes --stage cv                                  # P1-PRB-001 -> p1_probe_cv.json
    python -m btmri.audit.probes --stage test --official-test-audit          # P1-PRB-002..013 -> p1_probe_test_audit.json

Why probes exist: BRISC mixes sources, so file headers and global brightness may reveal the label without any anatomy.
Each probe is a scikit-learn Pipeline (imputer / scaler / encoder / model all fitted on TRAINING rows only, CLAUDE.md L4).
12 configurations = 3 feature sets x 2 tasks (binary, 4-class) x 2 models (logistic regression, HistGradientBoosting),
both with class_weight="balanced" so the metric of interest is balanced accuracy (mean recall per class; chance is the
same for any classifier: 0.50 binary, 0.25 4-class).

Leakage handling (L1/L5, exception E2): the CV stage never loads test labels into any fit. The test stage is a diagnostic
audit, allowed ONCE per configuration; it is guarded by an explicit ``--official-test-audit`` flag and refuses to
overwrite an existing audit file unless ``--rebuild-test-audit`` is also given (re-evaluating needs the Director's OK).
Per-class and subset breakdowns come from the SAME single prediction set (no re-fit, no second evaluation).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from btmri.audit.probe_features import (
    CLASSES,
    EXCLUDED_FEATURES_NOTE,
    FEATURE_SET_NAMES,
    FEATURE_SETS,
    TASKS,
    THUMB_CACHE,
    build_features,
    grouped_folds,
    labels,
    load_thumbnails,
    numeric_and_categorical,
    probe_splits,
)
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CV_RUN_ID = "P1-PRB-001"
CV_JSON, TEST_JSON = "p1_probe_cv.json", "p1_probe_test_audit.json"
MODELS = ("lr", "hgb")
MODEL_NAMES = {"lr": "LogisticRegression", "hgb": "HistGradientBoosting"}
CHANCE = {"binary": 0.50, "4class": 0.25}
PUBLISHED_REFERENCE = {
    "corpus": "Nickparvar (a different corpus; context only, not a target)",
    "source": "arXiv 2610.00421",
    "balanced_accuracy": {"binary": 0.959, "4class": 0.652},
}
SEED = 42


def config_keys() -> list[tuple[str, str, str]]:
    """The 12 probe configurations in a fixed order; the test run ids P1-PRB-002..013 follow this order."""
    return [(fs, task, m) for fs in FEATURE_SETS for task in TASKS for m in MODELS]


def test_run_id(index: int) -> str:
    """index 0..11 -> P1-PRB-002..P1-PRB-013."""
    return f"P1-PRB-{index + 2:03d}"


def key_str(fs: str, task: str, model: str) -> str:
    return f"{fs}-{task}-{model}"


def make_probe(model: str, X: pd.DataFrame, class_weight: str | None = "balanced") -> Pipeline:
    """One probe Pipeline.

    LR: median-impute + standardize numerics, one-hot the categorical (unknown categories ignored at predict time).
    HGB: numerics passed through (NaN handled natively by the trees), categorical one-hot encoded (dense).
    """
    num, cat = numeric_and_categorical("", X)
    if model == "lr":
        parts = [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num)]
        clf = LogisticRegression(max_iter=5000, class_weight=class_weight)
    elif model == "hgb":
        parts = [("num", "passthrough", num)]
        clf = HistGradientBoostingClassifier(random_state=SEED, class_weight=class_weight)
    else:
        raise ValueError(model)
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return Pipeline([("prep", ColumnTransformer(parts, sparse_threshold=0.0)), ("clf", clf)])


def _predict_from_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Hard label = argmax of the probability matrix (one call per model, so Dummy('stratified') stays self-consistent)."""
    return classes[np.argmax(proba, axis=1)]


def task_metrics(y: np.ndarray, proba: np.ndarray, classes: np.ndarray, task: str) -> dict:
    """Balanced accuracy, accuracy, macro-F1, ROC-AUC (binary: tumor score; 4-class: macro one-vs-rest).

    Subsets that miss a class get ``roc_auc = None`` (undefined). Binary also returns sensitivity (tumor recall) and
    specificity (no-tumor recall)."""
    pred = _predict_from_proba(proba, classes)
    present = np.unique(y)
    out = {
        "n": int(len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
    }
    full = list(classes) == list(present)
    if task == "binary":
        out["roc_auc"] = float(roc_auc_score(y, proba[:, list(classes).index(1)])) if full else None
        out["sensitivity"] = float(recall_score(y, pred, pos_label=1, zero_division=0)) if 1 in present else None
        out["specificity"] = float(recall_score(y, pred, pos_label=0, zero_division=0)) if 0 in present else None
    else:
        out["roc_auc"] = (
            float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=list(classes))) if full else None
        )
    return out


def summarize(per_fold: list[dict]) -> dict:
    """mean and std (ddof=0, over the 5 folds) of each numeric metric."""
    keys = [k for k in per_fold[0] if k != "n" and per_fold[0][k] is not None]
    return {
        "mean": {k: float(np.mean([f[k] for f in per_fold])) for k in keys},
        "std": {k: float(np.std([f[k] for f in per_fold])) for k in keys},
    }


def load_inputs(cfg: dict) -> dict:
    """Metadata, features (3 sets), labels, training-pool / test positions and the E1 folds (inside the training pool)."""
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"])).reset_index(drop=True)
    conflicts = pd.read_csv(repo_path(cfg["paths"]["processed_dir"]) / "label_conflicts.csv")
    thumbs = load_thumbnails(meta, repo_path(cfg["paths"]["raw_dir"]), repo_path(THUMB_CACHE))
    feats = build_features(meta, thumbs)
    y = labels(meta)
    tr_pos, te_pos = probe_splits(meta, conflicts)
    folds = grouped_folds(y["4class"][tr_pos], meta["dup_cluster_t1"].to_numpy()[tr_pos], seed=SEED)
    return {"meta": meta, "feats": feats, "y": y, "tr": tr_pos, "te": te_pos, "folds": folds, "conflicts": conflicts}


def fold_description(d: dict) -> list[dict]:
    """Per fold: sizes and 4-class counts (shows stratification worked and groups stayed whole)."""
    y4 = d["y"]["4class"][d["tr"]]
    return [
        {
            "fold": i,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "val_class_counts": {c: int((y4[va] == k).sum()) for k, c in enumerate(CLASSES)},
        }
        for i, (tr, va) in enumerate(d["folds"])
    ]


def run_cv(d: dict) -> dict:
    """Grouped 5-fold CV for the 12 probes + Dummy baselines + label-shuffle sanity + permutation importance (HGB, a & b)."""
    res, imp = {}, {}
    for fs, task, m in config_keys():
        X = d["feats"][fs].iloc[d["tr"]].reset_index(drop=True)
        y = d["y"][task][d["tr"]]
        per_fold, imps = [], []
        for tr, va in d["folds"]:
            pipe = make_probe(m, X).fit(X.iloc[tr], y[tr])
            per_fold.append(task_metrics(y[va], pipe.predict_proba(X.iloc[va]), pipe.classes_, task))
            if m == "hgb" and fs in ("a", "b"):  # importance on the VALIDATION fold only
                r = permutation_importance(
                    pipe, X.iloc[va], y[va], scoring="balanced_accuracy", n_repeats=5, random_state=SEED, n_jobs=1
                )
                imps.append(r.importances_mean)
        res[key_str(fs, task, m)] = {
            "feature_set": fs,
            "task": task,
            "model": m,
            "per_fold": per_fold,
            **summarize(per_fold),
        }
        if imps:
            mean = np.mean(imps, axis=0)
            order = np.argsort(-mean)
            imp[key_str(fs, task, m)] = {
                "metric": "balanced_accuracy drop when the feature is shuffled (validation folds, 5 repeats)",
                "all": {
                    X.columns[i]: {"mean_drop": float(mean[i]), "std_over_folds": float(np.std([v[i] for v in imps]))}
                    for i in order
                },
                "top10": [X.columns[i] for i in order[:10]],
            }
    dummies = {}
    for task in TASKS:
        y = d["y"][task][d["tr"]]
        Z = np.zeros((len(y), 1))
        dummies[task] = {}
        for strat in ("most_frequent", "stratified"):
            pf = []
            for tr, va in d["folds"]:
                dm = DummyClassifier(strategy=strat, random_state=SEED).fit(Z[tr], y[tr])
                pf.append(task_metrics(y[va], dm.predict_proba(Z[va]), dm.classes_, task))
            dummies[task][strat] = {"per_fold": pf, **summarize(pf)}
    return {"configs": res, "dummies": dummies, "label_shuffle": label_shuffle_sanity(d), "permutation_importance": imp}


def label_shuffle_sanity(d: dict, n_repeats: int = 5, n_repeats_train_only: int = 10) -> dict:
    """Chance check on probe (a)-binary-LR, same grouped folds.

    PRIMARY (the pass/fail row): the labels of the whole training pool are permuted once per repeat (seeds 42..), so labels
    carry no information about features in either the training or the validation part; the expected balanced accuracy is
    0.50 and the spread is small. SECONDARY (kept for transparency): only the TRAINING labels of each fold are permuted
    while validation labels stay true. That variant has the right mean but a large spread, because the features separate
    the true labels almost perfectly (a random sign of the fitted coefficient flips a fold between ~0.25 and ~0.75). Our
    first single draw of this variant gave 0.335; its mean over repeats is ~0.5 (see ``train_only_variant``)."""
    X = d["feats"]["a"].iloc[d["tr"]].reset_index(drop=True)
    y = d["y"]["binary"][d["tr"]]
    reps = []
    for r in range(n_repeats):
        ys = np.random.default_rng(SEED + r).permutation(y)
        pf = []
        for tr, va in d["folds"]:
            pipe = make_probe("lr", X).fit(X.iloc[tr], ys[tr])
            pf.append(task_metrics(ys[va], pipe.predict_proba(X.iloc[va]), pipe.classes_, "binary"))
        reps.append({"seed": SEED + r, "per_fold": pf, **summarize(pf)})
    ba = [r["mean"]["balanced_accuracy"] for r in reps]
    alt = []
    for r in range(n_repeats_train_only):
        pf = []
        for i, (tr, va) in enumerate(d["folds"]):
            ys = np.random.default_rng(1000 + 10 * r + i).permutation(y[tr])
            pipe = make_probe("lr", X).fit(X.iloc[tr], ys)
            pf.append(task_metrics(y[va], pipe.predict_proba(X.iloc[va]), pipe.classes_, "binary")["balanced_accuracy"])
        alt.append(float(np.mean(pf)))
    return {
        "config": "a-binary-lr",
        "what": "primary: labels of the whole training pool permuted (all folds), scored against the permuted labels",
        "repeats": reps,
        "mean": {"balanced_accuracy": float(np.mean(ba))},
        "std": {"balanced_accuracy": float(np.std(ba))},
        "balanced_accuracy_per_repeat": ba,
        "expected_range": [0.45, 0.55],
        "train_only_variant": {
            "what": "only training labels permuted per fold, validation labels true (first single draw gave 0.335)",
            "balanced_accuracy_per_repeat": alt,
            "mean": float(np.mean(alt)),
            "std": float(np.std(alt)),
        },
    }


def run_test_audit(d: dict) -> list[dict]:
    """E2: for each of the 12 configurations ONE fit on the training pool and ONE prediction of the official test.

    The same prediction set feeds: overall metrics, per-source-class recall, confusion matrix, the clean-t1 PREVIEW subset
    (test image kept iff its tier-1 cluster has no train image) and leaked vs non-leaked (nearest-train-neighbour rule)."""
    meta = d["meta"]
    te = d["te"]
    clean = (~meta["dup_cluster_t1_has_train"].to_numpy())[te]
    leaked = meta["test_has_train_match_t1"].fillna(False).to_numpy().astype(bool)[te]
    codes = meta["class_code"].to_numpy()[te]
    runs = []
    for i, (fs, task, m) in enumerate(config_keys()):
        X = d["feats"][fs]
        y = d["y"][task]
        pipe = make_probe(m, X).fit(X.iloc[d["tr"]], y[d["tr"]])  # fitted on train only (L4)
        proba = pipe.predict_proba(X.iloc[te])  # the ONE test prediction of this configuration
        yt = y[te]
        pred = _predict_from_proba(proba, pipe.classes_)
        labs = list(pipe.classes_)
        sub = lambda mask: task_metrics(yt[mask], proba[mask], pipe.classes_, task)  # noqa: E731
        runs.append(
            {
                "run_id": test_run_id(i),
                "config": key_str(fs, task, m),
                "feature_set": fs,
                "task": task,
                "model": m,
                "n_fit": int(len(d["tr"])),
                "n_test": int(len(te)),
                "split": "official test",
                "label": "paper-comparable, leakage-affected",
                "reason": "shortcut audit (E2)",
                "metrics": task_metrics(yt, proba, pipe.classes_, task),
                "per_source_class_recall": {c: float((pred[codes == c] == yt[codes == c]).mean()) for c in CLASSES},
                "per_source_class_n": {c: int((codes == c).sum()) for c in CLASSES},
                "confusion_matrix": {
                    "labels": ["no", "tumor"] if task == "binary" else list(CLASSES),
                    "rows_true_cols_pred": confusion_matrix(yt, pred, labels=labs).tolist(),
                },
                "clean_t1_preview": sub(clean),
                "leaked": sub(leaked),
                "non_leaked": sub(~leaked),
            }
        )
    return runs


def require_audit_flag(stage: str, official_test_audit: bool) -> None:
    """Hard gate (L5/E2): the test stage cannot start without the explicit flag. Exits with status 2 BEFORE any test data is read."""
    if stage == "test" and not official_test_audit:
        print(
            "REFUSED: the official-test audit needs the explicit --official-test-audit flag (CLAUDE.md L5, Phase 1 exception E2).",
            file=sys.stderr,
        )
        raise SystemExit(2)


def red_flags(cv: dict | None, runs: list[dict] | None) -> list[str]:
    """4-class balanced accuracy >= 0.80 on any probe is a RED FLAG (brief); binary >= 0.90 is expected and only noted."""
    flags = []
    for k, v in (cv or {}).get("configs", {}).items():
        if v["task"] == "4class" and v["mean"]["balanced_accuracy"] >= 0.80:
            flags.append(f"CV {k}: 4-class balanced accuracy {v['mean']['balanced_accuracy']:.3f} >= 0.80")
    for r in runs or []:
        if r["task"] == "4class" and r["metrics"]["balanced_accuracy"] >= 0.80:
            flags.append(
                f"official test {r['config']}: 4-class balanced accuracy {r['metrics']['balanced_accuracy']:.3f} >= 0.80"
            )
    return flags


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    ap.add_argument("--stage", choices=["cv", "test"], required=True)
    ap.add_argument("--official-test-audit", action="store_true", help="required for --stage test (L5, exception E2)")
    ap.add_argument(
        "--rebuild-test-audit",
        action="store_true",
        help="allow re-running the test stage over an existing audit file (identical code only)",
    )
    a = ap.parse_args(argv)
    require_audit_flag(a.stage, a.official_test_audit)
    cfg = load_config(a.config)
    out_dir = repo_path(cfg["paths"]["metrics_dir"])
    if a.stage == "test" and (out_dir / TEST_JSON).exists() and not a.rebuild_test_audit:
        print(
            f"REFUSED: {TEST_JSON} exists; each configuration is audited once on the official test (L5). Ask first, or pass --rebuild-test-audit.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    t0 = time.time()
    d = load_inputs(cfg)
    design = {
        "cv": "StratifiedGroupKFold(5, shuffle=True, random_state=42); y = 4-class label; groups = dup_cluster_t1; train minus 4 label-conflict images",
        "n_training_pool": int(len(d["tr"])),
        "n_official_test": int(len(d["te"])),
        "excluded_train_label_conflicts": sorted(d["conflicts"].loc[d["conflicts"]["split"] == "train", "basename"]),
        "test_label_conflicts_kept_in_official_test": sorted(
            d["conflicts"].loc[d["conflicts"]["split"] == "test", "basename"]
        ),
        "feature_sets": FEATURE_SET_NAMES,
        "excluded_features": EXCLUDED_FEATURES_NOTE,
        "class_weight": "balanced (both models)",
        "chance_balanced_accuracy": CHANCE,
        "published_reference_other_corpus": PUBLISHED_REFERENCE,
        "exception": "E1 (folds) / E2 (official-test audit)",
    }
    if a.stage == "cv":
        res = run_cv(d)
        metrics = {
            "design": design,
            "folds": fold_description(d),
            "metric_note": "std = population std (ddof=0) over the 5 folds",
            **res,
            "red_flags": red_flags(res, None),
            "runtime_s": round(time.time() - t0, 1),
        }
        write_metrics_json(
            out_dir / CV_JSON,
            run_id=CV_RUN_ID,
            phase=1,
            task="PRB",
            cfg=cfg,
            metrics=metrics,
            split="official train (grouped 5-fold CV, E1)",
            artifacts=[cfg["metadata"]["parquet"], THUMB_CACHE],
        )
        print(f"wrote {out_dir / CV_JSON} in {time.time() - t0:.0f}s")
        for k, v in res["configs"].items():
            print(f"{k:16s} bal-acc {v['mean']['balanced_accuracy']:.3f} +- {v['std']['balanced_accuracy']:.3f}")
        print("label-shuffle a-binary-lr:", round(res["label_shuffle"]["mean"]["balanced_accuracy"], 3))
        print(
            "dummies:",
            {
                t: {s: round(v["mean"]["balanced_accuracy"], 3) for s, v in dd.items()}
                for t, dd in res["dummies"].items()
            },
        )
        print("RED FLAGS:", metrics["red_flags"] or "none")
    else:
        runs = run_test_audit(d)
        metrics = {
            "design": design,
            "run_ids": [r["run_id"] for r in runs],
            "runs": runs,
            "note": "ONE fit-on-train / score-on-official-test per configuration; breakdowns from the same predictions; test labels fitted nothing",
            "red_flags": red_flags(None, runs),
            "runtime_s": round(time.time() - t0, 1),
        }
        write_metrics_json(
            out_dir / TEST_JSON,
            run_id="P1-PRB-002..013",
            phase=1,
            task="PRB",
            cfg=cfg,
            metrics=metrics,
            split="official test (audit, E2)",
            artifacts=[cfg["metadata"]["parquet"], THUMB_CACHE],
        )
        print(f"wrote {out_dir / TEST_JSON} in {time.time() - t0:.0f}s")
        for r in runs:
            print(
                f"{r['run_id']} {r['config']:16s} bal-acc {r['metrics']['balanced_accuracy']:.3f}  clean-t1 {r['clean_t1_preview']['balanced_accuracy']:.3f}"
            )
        print("RED FLAGS:", metrics["red_flags"] or "none")


if __name__ == "__main__":
    main()
