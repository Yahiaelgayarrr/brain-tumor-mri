"""Fit the non-torch baselines on one dev fold and score them like the CNNs (D-010, D-012, A12, A14).

``python -m btmri.train.baselines --config configs/baselines.yaml --fold 0 [--only name ...]``

One run ID (P3-BAS-NNN) per baseline. Outputs: models/<run_id>/{model.joblib, config.yaml, metrics.json},
reports/metrics/<run_id>.json (fit record) and <run_id>_val.json (``btmri.eval --split val``: cluster-bootstrap CIs, and the check
that the saved model reproduces the saved predictions), reports/predictions/<run_id>_val.parquet. Only dev rows are read (L1).
"""

from __future__ import annotations

import argparse
import shutil
import time
import warnings
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.exceptions import ConvergenceWarning

from btmri.data.datasets import fold_split
from btmri.eval.metrics import classification_panel, decide_argmax
from btmri.eval.predictions import predictions_frame, sample_info
from btmri.eval.runner import EvalEnv, run_eval
from btmri.models import baselines as B
from btmri.train.classify import RED_FLAG_ACCURACY, TrainDirs
from btmri.train.runs import reserve_run_id
from btmri.utils.config import DATA_SECTIONS, deep_merge
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.seed import set_seed


def load_baseline_config(path: str | Path) -> dict:
    """The shared P2 data sections + the baseline definitions (no torch training recipe, so none is recorded)."""
    run = load_config(repo_path(path))
    data_cfg = load_config(repo_path(run.pop("data_config")))
    return deep_merge({k: data_cfg[k] for k in DATA_SECTIONS}, run)


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)


def fit_baseline(
    name: str,
    cfg: dict,
    fold: int,
    dirs: TrainDirs | None = None,
    split_fn: Callable = fold_split,
    features_fn: Callable = B.baseline_features,
    info_fn: Callable = sample_info,
    n_boot: int = 1000,
) -> str:
    """Fit one baseline on the training part of ``fold``, score the validation part; returns the run ID."""
    dirs = dirs or TrainDirs()
    spec, seed = cfg["baselines"][name], int(cfg["seed"])
    set_seed(seed)
    t0 = time.time()
    order = list(cfg["data"]["class_order"])
    run_cfg = {**{k: cfg[k] for k in cfg if k != "baselines"}, "model": {"name": name, **spec}}
    train_rows, val_rows = split_fn(fold)
    y_train = np.array([order.index(c) for c in train_rows["class_code"]])
    y_val = np.array([order.index(c) for c in val_rows["class_code"]])
    X_train = features_fn(run_cfg, train_rows)
    X_val = features_fn(run_cfg, val_rows)

    run_id = reserve_run_id("BAS", dirs.models, [dirs.metrics, dirs.predictions], dirs.experiments_md)
    model_dir = dirs.models / run_id
    run_cfg.update(run_id=run_id, fold=int(fold))
    print(
        f"[{run_id}] {name}: fit on fold-{fold} train n={len(train_rows)}, val n={len(val_rows)}, features {X_train.shape[1]}",
        flush=True,
    )

    estimator = B.build_estimator(spec, X_train)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X_train, y_train)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    clf = estimator.named_steps["clf"] if hasattr(estimator, "named_steps") else estimator
    n_iter = getattr(clf, "n_iter_", None)

    (model_dir / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    joblib.dump(estimator, model_dir / B.MODEL_FILE)

    val_logits = B.predict_logits(estimator, X_val, len(order))
    pred = predictions_frame(
        val_rows["basename"].tolist(),
        y_val,
        val_logits,
        order,
        "split_group",
        val_rows["split_group"],
        info_fn(val_rows["basename"].tolist(), run_cfg),
    )
    dirs.predictions.mkdir(parents=True, exist_ok=True)
    pred_path = dirs.predictions / f"{run_id}_val.parquet"
    pred.to_parquet(pred_path, index=False)

    def panel(logits: np.ndarray, labels: np.ndarray) -> dict:
        probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        return classification_panel(labels, probs, decide_argmax(probs), order)

    val_panel, train_panel = panel(val_logits, y_val), panel(B.predict_logits(estimator, X_train, len(order)), y_train)
    red_flag = val_panel["accuracy"] >= RED_FLAG_ACCURACY
    metrics = {
        "task": cfg["task"],
        "class_order": order,
        "model": run_cfg["model"],
        "decision_rule": "argmax",
        "fold": int(fold),
        "n_train": int(len(train_rows)),
        "n_val": int(len(val_rows)),
        "train_class_counts": {c: int((y_train == i).sum()) for i, c in enumerate(order)},
        "val_class_counts": {c: int((y_val == i).sum()) for i, c in enumerate(order)},
        "n_features": int(X_train.shape[1]),
        "estimator": repr(estimator),
        "sklearn_version": sklearn.__version__,
        "converged": converged,
        "n_iter": None if n_iter is None else np.asarray(n_iter).ravel().tolist(),
        "val": val_panel,
        "train": train_panel,
        "train_minus_val_macro_f1": train_panel["macro_f1"] - val_panel["macro_f1"],
        "red_flag_val_accuracy_ge_99": bool(red_flag),
        "seconds_total": time.time() - t0,
    }
    metrics_path = dirs.metrics / f"{run_id}.json"
    write_metrics_json(
        metrics_path,
        run_id=run_id,
        phase=3,
        task="BAS",
        cfg=run_cfg,
        metrics=metrics,
        artifacts=[_rel(metrics_path), _rel(pred_path), _rel(model_dir / B.MODEL_FILE)],
        split=f"dev fold {fold} validation",
    )
    shutil.copyfile(metrics_path, model_dir / "metrics.json")

    env = EvalEnv(
        experiments_md=dirs.experiments_md,
        models_dir=dirs.models,
        metrics_dir=dirs.metrics,
        predictions_dir=dirs.predictions,
        load_rows=lambda split, k, final: split_fn(k)[1],
        baseline_features=features_fn,
        sample_info=info_fn,
    )
    _, m = run_eval(run_id, "val", env=env, n_boot=n_boot)
    rep = m["reproduces_saved_val"]
    if not rep["same_rows"] or rep["max_abs_logit_diff"] > 1e-6:
        raise RuntimeError(f"{run_id}: the saved model does not reproduce its validation predictions: {rep}")
    print(
        f"[{run_id}] val macro-F1 {val_panel['macro_f1']:.4f} bal-acc {val_panel['balanced_accuracy']:.4f} "
        f"(train macro-F1 {train_panel['macro_f1']:.4f}); converged={converged}; reproduces {rep}",
        flush=True,
    )
    if red_flag:
        print(f"[{run_id}] RED FLAG (L8): val accuracy >= 99% -> write a LEAKAGE CHECK paragraph")
    return run_id


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--only", nargs="+", default=None, help="subset of the baseline names in the config")
    a = ap.parse_args(argv)
    cfg = load_baseline_config(a.config)
    for name in a.only or list(cfg["baselines"]):
        fit_baseline(name, cfg, a.fold)


if __name__ == "__main__":
    main()
