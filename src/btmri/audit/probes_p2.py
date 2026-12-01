"""P2.5 shortcut probes on PROCESSED images: criterion (source trace), other probes, JPEG traces, P1 vs P2 comparison.

    python -m btmri.audit.probes_p2 --stage features                              # dev + official features (never internal-test)
    python -m btmri.audit.probes_p2 --stage cv                                    # P2-PRB-001 -> p2_probe_cv.json (+ criterion verdict)
    python -m btmri.audit.probes_p2 --stage cv_a12                                # P2-PRB-007: A12 criterion (ii*) + residual-shortcut record
    python -m btmri.audit.probes_p2 --stage test --official-test-audit            # P2-PRB-006-01..24 (only if criterion_a12 passed, once)
    python -m btmri.audit.probes_p2 --stage test_dry                              # same code on dev fold 0 (no official image is read)
    python -m btmri.audit.probes_p2 --stage traces                                # P2-PRB-003 -> p2_jpeg_traces.json + figure
    python -m btmri.audit.probes_p2 --stage compare                               # P2-PRB-004 -> p2_probe_comparison.json + figure

Why: D-004 (A9) says the source shortcut counts as removed when a *source-trace probe* (background statistics outside the
brain + JPEG blockiness inside it) is near chance on dev grouped CV. Each probe is a scikit-learn Pipeline (imputer / scaler /
model fitted on the training folds only, L4) with the SAME recipe as the P1 probes (``btmri.audit.probes.make_probe``), run on
``folds.csv`` (L2/L7). A "probe" is an audit instrument, not a model: it asks whether the label can be read without anatomy.

Leakage handling: features exist only for dev + official-test rows (``features_p2.feature_rows``); the internal-test is never
opened. The official test is scored once per configuration (E2-type audit): the stage refuses to run without
``--official-test-audit``, without a passing A12 criterion (``criterion_a12`` in ``p2_probe_cv.json``), or over an existing audit file
(there is no override flag: a second scoring of the same configuration needs the Director, CLAUDE.md L5). Every
sub-table (990 / clean-t1 / clean-t2, per class, per JPEG subsampling) is computed from the SAME predictions (no re-fit).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score

from btmri.audit import features_p2 as F
from btmri.audit.probe_features import CLASSES, INT_NUM, file_features, labels
from btmri.audit.probes import CHANCE, MODEL_NAMES, MODELS, _predict_from_proba, make_probe, summarize, task_metrics
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

TASKS = ("binary", "4class")
SEED = 42
CV_RUN_ID, TRACES_RUN_ID, COMPARE_RUN_ID = "P2-PRB-001", "P2-PRB-003", "P2-PRB-004"
A12_RUN_ID = (
    "P2-PRB-007"  # local choice: A12 criterion + residual-shortcut CV blocks (P2-PRB-005/006 were used in P2.5b)
)
# Audit ids follow the Director's P2.5c text (P2-PRB-006-xx). NB: P2.5b already used P2-PRB-006 for its blur diagnostics (own block in p2_probe_cv.json).
TEST_RUN_PREFIX = "P2-PRB-006"
AUDIT_PROBES = (
    "i",
    "ii_a12",
    "ii",
    "iii",
    "iv",
    "ref_scale",
)  # P2.5c: metadata, A12 criterion, full A9 set (diagnostic), thumbnail, texture, scale-only
RESIDUAL_PROBES = ("ref_scale", "res_logside", "res_projgrid")  # A12 item 2: documented residual shortcut
RES_EXTRA = {"res_logside": "log10 of the original crop side in px (monotone in the resize scale; LR sees it linearly)"}
A12_DEFINITION = (
    "(ii*) = background features (outside the 10-px-dilated head) + 8-px-grid blockiness features measured at the processed image's own grid; "
    "every projected-grid feature (blk_proj_*) removed (D-004 amendment A12 item 1). Dev grouped CV balanced accuracy <= 0.65 binary and <= 0.40 4-class for BOTH LR and HGB."
)
P1_REF = {"P1a": "a", "P1b": "b", "P1c": "c"}  # P1 feature sets recomputed on dev, evaluated on the P2 folds
P1_TO_P2 = {"i": "a", "ii": "b", "iii": "c"}  # mapping used in the comparison ((b) is NOT identical to (ii))
SUBSAMPLING = {-1: "grayscale (n/a)", 0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}
REF_PROBES = {
    "ref_plane": "plane code only (filename, one-hot)",
    "ref_scale": "crop/resize scale only (metadata)",
    "ref_plane_scale": "plane code + scale",
}
CV_PROBES = (*F.MAIN_PROBES, *F.ABLATION_PROBES, *P1_REF, *REF_PROBES)
Z_PROBES = (*F.MAIN_PROBES, *F.ABLATION_PROBES, *REF_PROBES)  # zeroed variant (P2.5b)
STOP_FILE_NOTE = "REFUSED"


# ------------------------------------------------------------------ data access
def load_meta() -> pd.DataFrame:
    return pd.read_parquet(repo_path("data/processed/metadata.parquet")).reset_index(drop=True)


def features_path(cfg: dict, variant: str = "unzeroed") -> str:
    return cfg["probes_p2"]["features_parquet" if variant == "unzeroed" else "features_parquet_zeroed"]


def load_table(cfg: dict, variant: str = "unzeroed") -> pd.DataFrame:
    """The cached feature table (dev + official test only). Re-asserts the L1 guard every time it is read."""
    ft = pd.read_parquet(repo_path(features_path(cfg, variant))).reset_index(drop=True)
    assert set(ft["role"].unique()) <= set(F.ALLOWED_ROLES), (
        "feature table contains a role other than dev / official_test"
    )
    return ft


def dev_table(ft: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Dev rows in table order; ``fold`` is checked against ``folds.csv`` (the only split file, L2)."""
    dev = ft[ft["role"] == "dev"].reset_index(drop=True)
    folds = pd.read_csv(repo_path("data/processed/folds.csv"))
    mp = dict(zip(folds["basename"], folds["fold"]))
    assert len(dev) == len(folds) == len(mp) and all(mp[b] == int(f) for b, f in zip(dev["basename"], dev["fold"])), (
        "fold column != folds.csv"
    )
    dev["fold"] = dev["fold"].astype(int)
    return dev


def official_table(ft: pd.DataFrame) -> pd.DataFrame:
    off = ft[ft["role"] == "official_test"].reset_index(drop=True)
    assert len(off) == 1000
    for c in ("is_excluded", "clean_t1", "clean_t2"):
        off[c] = off[c].astype(bool)
    return off


def fold_pairs(fold: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """folds.csv -> (train_idx, val_idx) for fold k = validation; the validation sets partition the dev rows."""
    pairs = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_splits)]
    assert sum(len(v) for _, v in pairs) == len(fold) and all(len(v) for _, v in pairs)
    return pairs


def feature_frame(probe: str, ft: pd.DataFrame, meta_by_name: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature matrix of a probe for the rows of ``ft`` (P2 sets from the table, P1 reference sets from raw metadata)."""
    if probe in F.FEATURE_SETS:
        return ft[F.FEATURE_SETS[probe]].astype(float).reset_index(drop=True)
    m = meta_by_name.loc[ft["basename"]].reset_index(drop=True)
    if probe == "res_logside":
        return pd.DataFrame(
            {
                "log10_crop_side": np.log10(
                    np.maximum(m["crop_x1"] - m["crop_x0"], m["crop_y1"] - m["crop_y0"]).astype(float)
                )
            }
        )
    if probe in REF_PROBES:
        cols = {}
        if "plane" in probe:
            cols.update({f"plane_{c}": (m["plane_code"] == c).astype(float) for c in ("ax", "co", "sa")})
        if "scale" in probe:
            cols["scale"] = m["scale"].astype(float)
        return pd.DataFrame(cols)
    a = file_features(m)
    if probe == "P1a":
        return a
    if probe == "P1b":
        return pd.concat([a, m[INT_NUM].astype(float)], axis=1)
    if probe == "P1c":
        return (
            ft[F.THUMB_R_COLS].astype(float).reset_index(drop=True).set_axis([f"t{i:02d}" for i in range(64)], axis=1)
        )
    raise ValueError(probe)


def probe_label(probe: str) -> str:
    if probe in RES_EXTRA:
        return f"documented residual shortcut (A12), not a criterion: {RES_EXTRA[probe]}"
    if probe in REF_PROBES:
        return f"diagnostic reference, not a criterion: {REF_PROBES[probe]}"
    return F.PROBE_NAMES.get(probe, f"P1 {P1_REF.get(probe, '?')} on P2 folds (raw images)")


def config_key(probe: str, task: str, model: str) -> str:
    return f"{probe}-{task}-{model}"


def proba_columns(task: str) -> list[str]:
    return ["p_tumor"] if task == "binary" else [f"p_{c}" for c in CLASSES]


def pred_rows(
    meta_cols: pd.DataFrame,
    key: str,
    probe: str,
    task: str,
    model: str,
    y: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
) -> pd.DataFrame:
    """Long-format per-image prediction rows (one config)."""
    out = meta_cols.copy()
    out.insert(0, "config", key)
    out.insert(1, "probe", probe)
    out.insert(2, "task", task)
    out.insert(3, "model", model)
    out["y_true"] = y
    out["y_pred"] = _predict_from_proba(proba, classes)
    if task == "binary":
        out["p_tumor"] = proba[:, list(classes).index(1)]
    else:
        for j, c in enumerate(CLASSES):
            out[f"p_{c}"] = proba[:, list(classes).index(j)]
    return out


# ------------------------------------------------------------------ CV
def cv_one(
    X: pd.DataFrame, y: np.ndarray, model: str, pairs: list, task: str
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Grouped 5-fold CV of one configuration. Returns (per-fold metrics, out-of-fold proba matrix, classes)."""
    oof, classes = None, None
    per_fold = []
    for tr, va in pairs:
        pipe = make_probe(model, X).fit(X.iloc[tr], y[tr])  # imputer + scaler + model on the TRAINING folds only (L4)
        pr = pipe.predict_proba(X.iloc[va])
        if oof is None:
            classes = pipe.classes_
            oof = np.full((len(y), pr.shape[1]), np.nan)
        assert list(pipe.classes_) == list(classes)
        oof[va] = pr
        per_fold.append(task_metrics(y[va], pr, pipe.classes_, task))
    assert not np.isnan(oof).any(), "out-of-fold predictions must cover every dev row exactly once"
    return per_fold, oof, classes


def dummy_rows(y: dict, pairs: list) -> dict:
    out = {}
    for task in TASKS:
        out[task] = {}
        Z = np.zeros((len(y[task]), 1))
        for strat in ("most_frequent", "stratified"):
            pf = []
            for tr, va in pairs:
                dm = DummyClassifier(strategy=strat, random_state=SEED).fit(Z[tr], y[task][tr])
                pf.append(task_metrics(y[task][va], dm.predict_proba(Z[va]), dm.classes_, task))
            out[task][strat] = {"per_fold": pf, **summarize(pf)}
    return out


def label_shuffle(Xs: pd.DataFrame, y: dict, pairs: list, repeats: int) -> dict:
    """Sanity: permute the labels of the WHOLE dev set (seeds 42..), score against the permuted labels; expect 0.50 / 0.25."""
    out = {}
    for task in TASKS:
        for m in MODELS:
            ba = []
            for r in range(repeats):
                ys = np.random.default_rng(SEED + r).permutation(y[task])
                pf, _, _ = cv_one(Xs, ys, m, pairs, task)
                ba.append(float(np.mean([f["balanced_accuracy"] for f in pf])))
            out[f"{task}-{m}"] = {
                "balanced_accuracy_per_repeat": ba,
                "mean": float(np.mean(ba)),
                "std": float(np.std(ba)),
                "chance": CHANCE[task],
            }
    return {
        "probe": "ii",
        "what": "labels of the whole dev set permuted once per repeat (seeds 42..), same folds",
        "repeats": repeats,
        "configs": out,
    }


def univariate_auc(dev: pd.DataFrame, cols: list[str], y_bin: np.ndarray) -> dict:
    """DESCRIPTIVE (nothing is selected from it): direction-free AUC max(a, 1-a) of each (ii) feature alone for tumor vs no-tumor
    on the whole dev set; NaN rows are dropped for that feature. Tells which features carry the signal."""
    rows = {}
    for c in cols:
        v = dev[c].to_numpy(float)
        ok = ~np.isnan(v)
        a = roc_auc_score(y_bin[ok], v[ok]) if ok.sum() > 10 and len(np.unique(y_bin[ok])) == 2 else float("nan")
        rows[c] = {"auc_direction_free": float(max(a, 1 - a)) if not np.isnan(a) else None, "n_nan": int((~ok).sum())}
    return dict(sorted(rows.items(), key=lambda kv: -(kv[1]["auc_direction_free"] or 0)))


def class_summary(df: pd.DataFrame, cols: list[str]) -> dict:
    """Per class_code mean of selected feature columns and the share of images without any outside pixel."""
    out = {}
    for c in CLASSES:
        g = df[df["class_code"] == c]
        out[c] = {
            "n": int(len(g)),
            **{k: (None if g[k].isna().all() else float(g[k].mean())) for k in cols},
            "share_no_outside_px": float((g["n_outside_px"] == 0).mean()),
        }
    return out


def criterion_verdict(cv_cfgs: dict, lim: dict, probe: str = "ii") -> dict:
    """Criterion: ``probe`` balanced accuracy (dev CV mean) <= limit (0.65 binary, 0.40 4-class) for BOTH models.

    ``probe="ii"`` is the A9 original (history, superseded); ``probe="ii_a12"`` is the A12 criterion (ii*)."""

    def part(task: str, limit: float) -> dict:
        v = {m: cv_cfgs[config_key(probe, task, m)]["mean"]["balanced_accuracy"] for m in MODELS}
        return {**v, "max": max(v.values()), "limit": limit, "pass": bool(max(v.values()) <= limit)}

    b, f = part("binary", lim["binary"]), part("4class", lim["four_class"])
    rule = (
        "probe (ii) dev-CV balanced accuracy <= 0.65 binary and <= 0.40 4-class for both LR and HGB (D-004 amendment A9)"
        if probe == "ii"
        else A12_DEFINITION
    )
    return {"probe": probe, "binary": b, "four_class": f, "pass": bool(b["pass"] and f["pass"]), "rule": rule}


def run_cv(cfg: dict, variant: str = "unzeroed") -> tuple[dict, pd.DataFrame]:
    """CV of every probe on one image variant. The zeroed variant skips the P1 reference sets (they use raw files: unchanged)."""
    p = cfg["probes_p2"]
    ft = load_table(cfg, variant)
    dev = dev_table(ft, cfg)
    meta = load_meta().set_index("basename")
    y = labels(dev)
    pairs = fold_pairs(dev["fold"].to_numpy(), p["n_splits"])
    ids = dev[["basename", "fold", "class_code"]]
    results, preds = {}, []
    for probe in CV_PROBES if variant == "unzeroed" else Z_PROBES:
        X = feature_frame(probe, dev, meta)
        for task in TASKS:
            for m in MODELS:
                t0 = time.time()
                pf, oof, classes = cv_one(X, y[task], m, pairs, task)
                key = config_key(probe, task, m)
                results[key] = {
                    "probe": probe,
                    "probe_name": probe_label(probe),
                    "task": task,
                    "model": m,
                    "n_features": int(X.shape[1]),
                    "per_fold": pf,
                    **summarize(pf),
                }
                preds.append(pred_rows(ids, key, probe, task, m, y[task], oof, classes))
                print(
                    f"{key:18s} bal-acc {results[key]['mean']['balanced_accuracy']:.3f} +- {results[key]['std']['balanced_accuracy']:.3f}  ({time.time() - t0:.0f}s)",
                    flush=True,
                )
    pred_df = pd.concat(preds, ignore_index=True)
    crit = criterion_verdict(results, p["criterion"])
    shuffle = label_shuffle(feature_frame("ii", dev), y, pairs, p["label_shuffle_repeats"])
    bg_cols = ["bg_zero_frac", "bg_mean", "bg_std", "bg_le2_frac", "n_outside_px", "blk_proj_all", "rawblk_all"]
    metrics = {
        "design": {
            "cv": "folds.csv fold k = validation, the other 4 dev folds = training (D-018/D-006); StratifiedGroupKFold groups = split_group",
            "n_dev": int(len(dev)),
            "dev_per_class": {c: int((dev["class_code"] == c).sum()) for c in CLASSES},
            "n_folds": p["n_splits"],
            "feature_sets": {k: F.PROBE_NAMES[k] for k in (*F.MAIN_PROBES, *F.ABLATION_PROBES)},
            "p1_reference_sets": {
                k: f"P1 feature set ({v}) recomputed for dev images, evaluated on the P2 folds"
                for k, v in P1_REF.items()
            },
            "feature_columns": {k: v for k, v in F.FEATURE_SETS.items()},
            "class_weight": "balanced (both models)",
            "brain_mask": "threshold + P2.2 morphology + largest contour filled; outside = not within dilate_px of it",
            "dilate_px": p["dilate_px"],
            "chance_balanced_accuracy": CHANCE,
            "internal_test_used": False,
            "image_variant": variant,
            "internal_test_rows_in_feature_table": int((ft["role"] == "internal_test").sum()),
        },
        "metric_note": "std = population std (ddof=0) over the 5 folds",
        "configs": results,
        "dummies": dummy_rows(y, pairs),
        "label_shuffle": shuffle,
        "criterion": crit,
        "feature_diagnostics": {
            "per_class_means_dev": class_summary(dev, bg_cols),
            "univariate_auc_ii_dev": univariate_auc(dev, F.FEATURE_SETS["ii"], y["binary"]),
        },
        "oof_predictions": {
            "rows": int(len(pred_df)),
            "configs": int(pred_df["config"].nunique()),
            "rows_per_config": int(len(dev)),
        },
    }
    return metrics, pred_df


def check_oof_coverage(pred_df: pd.DataFrame, n_dev: int) -> None:
    g = pred_df.groupby("config")["basename"]
    assert (g.nunique() == n_dev).all() and (g.size() == n_dev).all(), (
        "OOF predictions must cover every dev row exactly once"
    )


# ------------------------------------------------------------------ official audit
def test_run_id(i: int) -> str:
    return f"{TEST_RUN_PREFIX}-{i + 1:02d}"


def test_configs() -> list[tuple[str, str, str]]:
    """The 24 audit configurations in a fixed order (6 probes x {binary, 4class} x {lr, hgb}); run ids P2-PRB-006-01..24 follow it."""
    return [(p, t, m) for p in AUDIT_PROBES for t in TASKS for m in MODELS]


def subset_masks(off: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row masks of the reported subsets (all computed from the SAME predictions). Empty subsets are dropped (only the dev dry run has any)."""
    cand = {
        "all_1000": np.ones(len(off), bool),
        "non_excluded_990": ~off["is_excluded"].fillna(False).astype(bool).to_numpy(),
        "clean_t1": off["clean_t1"].fillna(False).astype(bool).to_numpy(),
        "clean_t2": off["clean_t2"].fillna(False).astype(bool).to_numpy(),
    }
    return {k: v for k, v in cand.items() if v.any()}


def breakdowns(off: pd.DataFrame, y: np.ndarray, pred: np.ndarray) -> dict:
    """Per source class recall and error table by class x raw JPEG chroma subsampling (same predictions)."""
    sub = off["jpeg_subsampling"].fillna(-1).astype(int).map(SUBSAMPLING).to_numpy()
    cls = off["class_code"].to_numpy()
    by_class = {
        c: {"n": int((cls == c).sum()), "recall": float((pred[cls == c] == y[cls == c]).mean())}
        for c in CLASSES
        if (cls == c).any()
    }
    tab = {}
    for c in CLASSES:
        tab[c] = {}
        for s in sorted(set(sub[cls == c])):
            k = (cls == c) & (sub == s)
            err = int((pred[k] != y[k]).sum())
            tab[c][s] = {"n": int(k.sum()), "n_error": err, "error_rate": err / int(k.sum())}
    return {"per_source_class": by_class, "error_by_class_and_jpeg_subsampling": tab}


def meningioma_444_answer(pred_df: pd.DataFrame, p1_ref: dict | None) -> dict:
    """P1's question image by image: are the official-test meningioma with raw JPEG chroma 4:4:4 the ones the BINARY probes call 'no tumor'?

    Uses only the saved per-image predictions (no new scoring). 'called no tumor' = binary y_pred == 0. ``jpeg_subsampling`` is the RAW file's header
    field: it is NOT a feature of any P2 probe (processed PNGs carry none), so a high error rate here would mean the pixels still carry the setting."""
    b = pred_df[(pred_df["task"] == "binary") & (pred_df["class_code"] == "me")].copy()
    b["is444"] = b["jpeg_subsampling"].fillna(-1).astype(int).eq(0)
    per_cfg, wrong_sets = {}, {}
    for cfg_key, g in b.groupby("config", sort=False):
        w = g["y_pred"] == 0
        a, o = g[g["is444"]], g[~g["is444"]]
        per_cfg[cfg_key] = {
            "run_id": g["run_id"].iat[0],
            "n_meningioma": int(len(g)),
            "n_444": int(len(a)),
            "n_444_called_no_tumor": int((a["y_pred"] == 0).sum()),
            "rate_444_called_no_tumor": float((a["y_pred"] == 0).mean()),
            "n_other_called_no_tumor": int((o["y_pred"] == 0).sum()),
            "n_other": int(len(o)),
            "rate_other_called_no_tumor": float((o["y_pred"] == 0).mean()),
        }
        wrong_sets[cfg_key] = set(g.loc[w & g["is444"], "basename"])
    n444 = int(next(iter(per_cfg.values()))["n_444"])
    both = set.intersection(*wrong_sets.values()) if wrong_sets else set()
    any_ = set.union(*wrong_sets.values()) if wrong_sets else set()
    return {
        "question": "P1 found 115 official-test meningioma with 4:4:4 and 115 binary errors; are they the same images? (answered here per image, same predictions)",
        "p1_reference": p1_ref,
        "n_official_meningioma_444": n444,
        "per_binary_config": per_cfg,
        "images_444_called_no_tumor_by_ALL_binary_configs": len(both),
        "images_444_called_no_tumor_by_ANY_binary_config": len(any_),
        "note": "jpeg_subsampling is raw-header information used only to label rows AFTER prediction; no P2 probe sees it",
    }


def run_audit(
    train: pd.DataFrame, target: pd.DataFrame, meta: pd.DataFrame, *, dry: bool = False
) -> tuple[dict, pd.DataFrame]:
    """One fit on ``train`` (all dev) + ONE scoring of ``target`` per configuration; every subset / breakdown from the same predictions.

    ``dry=True`` (stage ``test_dry``): ``train`` = dev folds 1-4, ``target`` = dev fold 0, so the whole path (fit, score, subsets, breakdowns, answer)
    is exercised without a single official image. The real audit passes dev (3,920) and the official table (1,000)."""
    ytr, yte = labels(train), labels(target)
    ids = target[["basename", "class_code", "is_excluded", "clean_t1", "clean_t2", "jpeg_subsampling"]]
    masks = subset_masks(target)
    runs, preds = [], []
    for i, (probe, task, m) in enumerate(test_configs()):
        Xd, Xo = feature_frame(probe, train, meta), feature_frame(probe, target, meta)
        pipe = make_probe(m, Xd).fit(Xd, ytr[task])  # fitted on ALL dev (L4); target labels fit nothing
        proba = pipe.predict_proba(Xo)  # the ONE scoring of this configuration
        pred = _predict_from_proba(proba, pipe.classes_)
        key, rid = config_key(probe, task, m), test_run_id(i)
        met = {name: task_metrics(yte[task][mk], proba[mk], pipe.classes_, task) for name, mk in masks.items()}
        runs.append(
            {
                "run_id": rid,
                "config": key,
                "probe": probe,
                "probe_name": probe_label(probe),
                "task": task,
                "model": m,
                "n_fit": int(len(train)),
                "n_test": int(len(target)),
                "split": "official test" if not dry else "DRY RUN (dev fold 0)",
                "label": "audit probe, not a model; paper-comparable, leakage-affected",
                "n_features": int(Xd.shape[1]),
                "reason": "shortcut audit (E2-type), D-004 amendment A12",
                "metrics": met,
                **breakdowns(target, yte[task], pred),
                "confusion_matrix": {
                    "labels": ["no", "tumor"] if task == "binary" else list(CLASSES),
                    "rows_true_cols_pred": pd.crosstab(yte[task], pred)
                    .reindex(index=list(pipe.classes_), columns=list(pipe.classes_), fill_value=0)
                    .to_numpy()
                    .tolist(),
                },
            }
        )
        pr = pred_rows(ids, key, probe, task, m, yte[task], proba, pipe.classes_)
        pr.insert(0, "run_id", rid)
        preds.append(pr)
        first = next(iter(met))
        print(
            f"{rid} {key:18s} bal-acc "
            + " | ".join(f"{k} {v['balanced_accuracy']:.3f}" for k, v in met.items())
            + f"  (first subset {first})",
            flush=True,
        )
    pred_df = pd.concat(preds, ignore_index=True)
    me = target[target["class_code"] == "me"]
    p1 = None
    p1p = repo_path("reports/metrics/p1_probe_error_analysis.json")
    if p1p.exists():
        e = json.loads(p1p.read_text())["metrics"]
        p1 = {
            "file": "reports/metrics/p1_probe_error_analysis.json",
            "with_444": e["test_meningioma"]["with_444"],
            "n_meningioma": e["test_meningioma"]["n"],
            "tumor_called_no_tumor_counts": e.get("tumor_called_no_tumor_counts_distinct"),
            "all_errors_are_meningioma": e.get("all_errors_are_meningioma"),
        }
    metrics = {
        "design": {
            "fit": "all dev (3,920) -> official test (1,000) once per configuration",
            "n_configs": len(runs),
            "image_variant": "zeroed",
            "probes": {k: probe_label(k) for k in AUDIT_PROBES},
            "subsets": {
                "all_1000": "as released",
                "non_excluded_990": "10 excluded rows removed",
                **{k: int(v.sum()) for k, v in masks.items() if k.startswith("clean")},
            },
            "meningioma_jpeg_subsampling_official": me["jpeg_subsampling"]
            .fillna(-1)
            .astype(int)
            .map(SUBSAMPLING)
            .value_counts()
            .to_dict(),
            "dry_run": dry,
        },
        "run_ids": [r["run_id"] for r in runs],
        "runs": runs,
        "meningioma_444": meningioma_444_answer(pred_df, p1),
        "note": "ONE fit-on-dev / score-on-official per configuration; every subset and breakdown comes from the same predictions",
    }
    return metrics, pred_df


def official_audit(cfg: dict) -> tuple[dict, pd.DataFrame]:
    """The real audit: all dev rows fit, the 1,000 official rows scored once per configuration (zeroed images)."""
    ft = load_table(cfg, "zeroed")
    return run_audit(dev_table(ft, cfg), official_table(ft), load_meta().set_index("basename"))


def dry_audit(cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Dry run on dev only: fit on folds 1-4, 'score' fold 0. Reads NO official row (the table is filtered to dev before anything else)."""
    dev = dev_table(load_table(cfg, "zeroed"), cfg)
    assert (dev["role"] == "dev").all()
    return run_audit(
        dev[dev["fold"] != 0].reset_index(drop=True),
        dev[dev["fold"] == 0].reset_index(drop=True),
        load_meta().set_index("basename"),
        dry=True,
    )


# ------------------------------------------------------------------ gating + logs
def require_audit_flag(stage: str, flag: bool) -> None:
    if stage == "test" and not flag:
        print(
            f"{STOP_FILE_NOTE}: the official-test audit needs the explicit --official-test-audit flag (CLAUDE.md L5).",
            file=sys.stderr,
        )
        raise SystemExit(2)


def require_fresh_audit(out_json: Path, out_pred: Path) -> None:
    """One scoring per configuration (L5): refuse when the audit JSON or the predictions already exist. There is no override flag."""
    for f in (out_json, out_pred):
        if f.exists():
            print(
                f"{STOP_FILE_NOTE}: {f.name} exists; each configuration is scored once on the official test (L5). Re-scoring needs the Director.",
                file=sys.stderr,
            )
            raise SystemExit(2)


def require_criterion_pass(cfg: dict) -> dict:
    """The official audit runs only after a finished A12 CV stage whose criterion (ii*) passed (A12 item 1)."""
    path = repo_path(cfg["paths"]["metrics_dir"]) / cfg["probes_p2"]["cv_json"]
    if not path.exists():
        print(f"{STOP_FILE_NOTE}: run --stage cv first ({path.name} missing).", file=sys.stderr)
        raise SystemExit(2)
    crit = json.loads(path.read_text())["metrics"].get("criterion_a12")
    if crit is None:
        print(f"{STOP_FILE_NOTE}: run --stage cv_a12 first (criterion_a12 missing in {path.name}).", file=sys.stderr)
        raise SystemExit(2)
    if not crit["pass"]:
        print(
            f"{STOP_FILE_NOTE}: the A12 criterion (ii*) FAILED (binary {crit['binary']['max']:.3f}, 4-class {crit['four_class']['max']:.3f}); "
            "the official audit is skipped until the Director decides.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return crit


def log_rows(audit: dict, ts: str) -> list[str]:
    """Rows for the 'Test-set evaluation log' of docs/03_EXPERIMENTS.md (numbers copied from the JSON)."""
    rows = []
    for r in audit["metrics"]["runs"]:
        m = r["metrics"]["all_1000"]["balanced_accuracy"]
        rows.append(
            f"| {ts} | {r['run_id']} | {r['config']} ({MODEL_NAMES[r['model']]}, fit on all dev 3,920, zeroed images) — audit probe, not a model | official — paper-comparable, leakage-affected | "
            f"shortcut audit (E2-type, A12) | `reports/metrics/p2_probe_test_audit.json` → runs[{r['run_id']}]; bal-acc {m:.3f} (all 1,000) | Director, P2.5c task |"
        )
    return rows


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    ap.add_argument(
        "--stage",
        choices=[
            "features",
            "features_z",
            "cv",
            "cv_z",
            "diag_blur",
            "cv_a12",
            "test_dry",
            "test",
            "traces",
            "compare",
        ],
        required=True,
    )
    ap.add_argument("--official-test-audit", action="store_true", help="required for --stage test (L5, E2-type audit)")
    a = ap.parse_args(argv)
    require_audit_flag(a.stage, a.official_test_audit)
    cfg = load_config(a.config)
    p = cfg["probes_p2"]
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    t0 = time.time()
    if a.stage in ("features", "features_z"):
        variant = "unzeroed" if a.stage == "features" else "zeroed"
        meta = load_meta()
        ft = F.build_feature_table(meta, cfg, variant)
        assert not ft["basename"].isin(meta.loc[meta["role"] == "internal_test", "basename"]).any()
        out = repo_path(features_path(cfg, variant))
        out.parent.mkdir(parents=True, exist_ok=True)
        ft.to_parquet(out, index=False)
        print(f"wrote {out} {ft.shape} in {time.time() - t0:.0f}s; roles {ft['role'].value_counts().to_dict()}")
    elif a.stage == "cv":
        metrics, pred_df = run_cv(cfg)
        check_oof_coverage(pred_df, metrics["design"]["n_dev"])
        metrics["runtime_s"] = round(time.time() - t0, 1)
        pp = mdir / p["cv_predictions"]
        pred_df.to_parquet(pp, index=False)
        write_metrics_json(
            mdir / p["cv_json"],
            run_id=CV_RUN_ID,
            phase=2,
            task="PRB",
            cfg=cfg,
            metrics=metrics,
            split="dev grouped 5-fold CV (folds.csv)",
            artifacts=[p["features_parquet"], f"reports/metrics/{p['cv_predictions']}", "data/processed/folds.csv"],
        )
        c = metrics["criterion"]
        print(
            f"CRITERION (ii): binary max {c['binary']['max']:.3f} (limit {c['binary']['limit']}), 4-class max {c['four_class']['max']:.3f} (limit {c['four_class']['limit']}) -> "
            f"{'PASS' if c['pass'] else 'FAIL'}"
        )
        print("label-shuffle:", {k: round(v["mean"], 3) for k, v in metrics["label_shuffle"]["configs"].items()})
    elif a.stage == "test":
        require_criterion_pass(cfg)
        out, out_pred = mdir / p["test_json"], mdir / p["test_predictions"]
        require_fresh_audit(out, out_pred)
        metrics, pred_df = official_audit(cfg)
        assert pred_df.groupby("run_id").size().eq(1000).all() and pred_df["run_id"].nunique() == len(test_configs()), (
            "official predictions must be 1,000 rows per configuration"
        )
        metrics["runtime_s"] = round(time.time() - t0, 1)
        pred_df.to_parquet(
            out_pred, index=False
        )  # predictions first: if the JSON write failed, the guard still blocks a second scoring
        write_metrics_json(
            out,
            run_id=TEST_RUN_PREFIX,
            phase=2,
            task="PRB",
            cfg=cfg,
            metrics=metrics,
            split="official test (audit, E2-type)",
            artifacts=[p["features_parquet_zeroed"], f"reports/metrics/{p['test_predictions']}"],
        )
        print(f"wrote {out}")
    elif a.stage == "test_dry":
        metrics, pred_df = dry_audit(cfg)
        print(
            f"dry run ok: {len(metrics['runs'])} configs, {len(pred_df)} prediction rows, subsets {list(metrics['runs'][0]['metrics'])}; nothing written"
        )
    elif a.stage == "cv_a12":
        from btmri.audit import probes_p2_a12 as A

        A.run_cv_a12(cfg)
    elif a.stage == "cv_z":
        from btmri.audit import probes_p2_zeroed as Z

        Z.run_cv_zeroed(cfg)
    elif a.stage == "diag_blur":
        from btmri.audit import probes_p2_zeroed as Z

        Z.run_blur_diagnostics(cfg)
    else:
        from btmri.audit import probes_p2_reports as R

        (R.run_traces if a.stage == "traces" else R.run_compare)(cfg)


if __name__ == "__main__":
    main()
