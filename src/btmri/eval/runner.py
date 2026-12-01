"""Evaluate one saved model on one split: the only code path that may open a test set (CLAUDE.md L1, L5; D-012, D-018).

Two locks protect the test sets: (1) :mod:`btmri.eval.gate` (``--final`` + test-set log), checked here and not only in the CLI;
(2) the P2 guarded loaders and datasets, which raise ``PermissionError`` unless ``final=True``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from btmri.data import splits
from btmri.data.datasets import ClassificationDataset, fold_split
from btmri.data.transforms import build_transform
from btmri.eval import counterfactual as cfx
from btmri.eval import gate
from btmri.eval.bootstrap import cluster_bootstrap
from btmri.eval.calibration import apply_temperature, load_calibration, load_rule_set
from btmri.eval.metrics import classification_panel, decide_argmax, decide_threshold, ece
from btmri.eval.predictions import arrays_from_frame, predictions_frame, sample_info
from btmri.models import baselines, build_model
from btmri.train.data import TaskSpec, task_spec
from btmri.train.engine import amp_dtype, predict
from btmri.train.runs import phase_of
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import DOCS, METRICS, MODELS, REPO_ROOT, REPORTS
from btmri.utils.run_meta import git_state
from btmri.utils.seed import set_seed

CLUSTER_COL = {
    "val": "split_group",
    "internal_test": "split_group",
    "official": "split_group_all",
    "clean_t1": "split_group_all",
    "clean_t2": "split_group_all",
}  # D-018 A9/A14
PROCESSED = "data/processed"
SMALL_N_CLASS = 30  # a per-class CI over fewer true images is marked "wide (small n)"
SPARSE_N_BIN = 10  # an original-scale bin (or class within it) with fewer images is marked "sparse"


# ------------------------------------------------------------------ real data sources (tests inject fakes)
def load_rows(split: str, fold: int, final: bool) -> pd.DataFrame:
    """Rows of one split. Test lists come only from the guarded P2 loaders, which get the caller's ``final`` flag."""
    if split == "val":
        return fold_split(fold)[1]
    if split == "internal_test":
        return splits.load_internal_test(final=final)
    if split == "official":
        return splits.load_official_test(final=final)  # all 1,000 rows as released, is_excluded flags
    rows = splits.load_clean_test(int(split[-1]), final=final)
    noisy = pd.read_parquet(repo_path(f"{PROCESSED}/metadata.parquet"), columns=["basename", "plane_label_noisy"])
    return rows.merge(noisy, on="basename", how="left", validate="one_to_one")


def load_exclusions() -> set[str]:
    return set(pd.read_csv(repo_path(f"{PROCESSED}/exclusions.csv"))["basename"])


def make_dataset(rows: pd.DataFrame, cfg: dict, spec: TaskSpec, final: bool):
    return spec.dataset_cls(rows, cfg, build_transform(cfg, train=False), final=final)


def make_image_dataset(rows: pd.DataFrame, cfg: dict, final: bool):
    """Images of exactly these rows, nothing dropped (PlaneDataset would drop the noisy-label ones we want to report)."""
    return ClassificationDataset(rows, cfg, build_transform(cfg, train=False), final=final)


def make_counterfactual_dataset(basenames: list[str], target_side: int, jpeg_quality: int | None, final: bool):
    return cfx.CounterfactualDataset(basenames, target_side, jpeg_quality, final=final)


@dataclass
class EvalEnv:
    """Locations and data sources. The CLI always uses the defaults: there is no flag that redirects the test-set log."""

    experiments_md: Path = DOCS / "03_EXPERIMENTS.md"
    models_dir: Path = MODELS
    metrics_dir: Path = METRICS
    predictions_dir: Path = REPORTS / "predictions"
    load_rows: Callable = field(default=load_rows)
    load_exclusions: Callable = field(default=load_exclusions)
    make_dataset: Callable = field(default=make_dataset)
    make_image_dataset: Callable = field(default=make_image_dataset)
    sample_info: Callable = field(default=sample_info)
    make_counterfactual_dataset: Callable = field(default=make_counterfactual_dataset)
    baseline_features: Callable = field(default=baselines.baseline_features)


def _rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


# ------------------------------------------------------------------ metrics of one decision rule
def _headline_fn(order: list[str], precision_per_class: bool = False) -> Callable[[pd.DataFrame], dict[str, float]]:
    prob_cols = [f"prob_{c}" for c in order]

    def fn(d: pd.DataFrame) -> dict[str, float]:
        y, pred, probs = d["true_idx"].to_numpy(), d["_pred"].to_numpy(), d[prob_cols].to_numpy()
        p = classification_panel(y, probs, pred, order)
        out = {
            k: p[k]
            for k in (
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "macro_roc_auc_ovr",
            )
        }
        for c in order:
            out[f"f1_{c}"], out[f"recall_{c}"] = p["per_class"][c]["f1"], p["per_class"][c]["recall"]
            if precision_per_class:
                out[f"precision_{c}"] = p["per_class"][c]["precision"]
        for k, v in p.get("binary_tumor", {}).items():
            if k not in ("tp", "fp", "tn", "fn"):
                out[f"tumor_{k}"] = v
        out["ece"] = ece(probs, y)[0]
        return out

    return fn


def _scale_bin(sub: pd.DataFrame, order: list[str]) -> dict:
    """Accuracy and per-class recall of one original-scale bin, with the sparse flags."""
    per_class = {}
    for i, c in enumerate(order):
        mine = sub[sub["true_idx"] == i]
        per_class[c] = {
            "n": int(len(mine)),
            "recall": float((mine["_pred"] == i).mean()) if len(mine) else None,
            "sparse": len(mine) < SPARSE_N_BIN,
        }
    return {
        "n": int(len(sub)),
        "accuracy": float((sub["true_idx"] == sub["_pred"]).mean()),
        "sparse": len(sub) < SPARSE_N_BIN,
        "per_class": per_class,
    }


def evaluate_rule(
    df: pd.DataFrame, pred: np.ndarray, order: list[str], cluster_col: str, task: str, n_boot: int, seed: int
) -> dict:
    """Overall panel + cluster-bootstrap CIs, and (tumor task) the per-plane and per-original-scale-bin breakdowns."""
    d = df.assign(_pred=pred)
    fn, prob_cols = _headline_fn(order, precision_per_class=True), [f"prob_{c}" for c in order]

    def block(sub: pd.DataFrame) -> dict:
        panel = classification_panel(sub["true_idx"], sub[prob_cols], sub["_pred"], order)
        return {
            "n": int(len(sub)),
            "n_clusters": int(sub[cluster_col].nunique()),
            "panel": panel,
            "small_n_classes": [c for c in order if panel["per_class"][c]["support"] < SMALL_N_CLASS],
            "ci95": cluster_bootstrap(fn, sub, cluster_col, n_boot, seed),
        }

    out = {"overall": block(d)}
    if task == "tumor4":
        out["per_plane"] = {str(p): block(sub) for p, sub in d.groupby("plane")}
        out["per_scale_bin"] = {str(b): _scale_bin(sub, order) for b, sub in d.groupby("orig_side_bin")}
    return out


# ------------------------------------------------------------------ plane breakdowns (D-014)
def plane_blocks(d: pd.DataFrame, pred: np.ndarray, order: list[str], cluster_col: str, n_boot: int, seed: int) -> dict:
    """Plane accuracy per true plane and within each tumor class (``tumor_class`` column), with cluster-bootstrap CIs."""
    d = d.assign(_correct=np.asarray(pred) == d["true_idx"].to_numpy())

    def block(sub: pd.DataFrame) -> dict:
        return {
            "n": int(len(sub)),
            "n_clusters": int(sub[cluster_col].nunique()),
            "n_correct": int(sub["_correct"].sum()),
            "accuracy": float(sub["_correct"].mean()),
            "ci95": cluster_bootstrap(lambda s: float(s["_correct"].mean()), sub, cluster_col, n_boot, seed),
        }

    return {
        "per_plane": {c: block(d[d["true_idx"] == i]) for i, c in enumerate(order) if (d["true_idx"] == i).any()},
        "per_tumor_class": {str(c): block(sub) for c, sub in d.groupby("tumor_class")},
    }


def _noisy_predictions(
    env: "EvalEnv", model, rows: pd.DataFrame, order: list[str], cfg: dict, final: bool, device, dtype
) -> list[dict]:
    """Predictions of the ``plane_label_noisy`` images, reported separately and in no metric (D-019)."""
    if not len(rows):
        return []
    ds = env.make_image_dataset(rows, cfg, final)
    logits, _, names = predict(model, _loader(ds, cfg), device, dtype)
    assert names == rows["basename"].tolist(), "noisy-image order changed"
    probs = apply_temperature(logits)
    return [
        {
            "image_id": n,
            "tumor_class": str(r.class_code),
            "filename_plane": str(r.plane_code),
            "predicted_plane": order[int(p.argmax())],
            "agrees_with_filename": order[int(p.argmax())] == r.plane_code,
            "probs": {c: float(p[i]) for i, c in enumerate(order)},
        }
        for n, r, p in zip(names, rows.itertuples(), probs)
    ]


# ------------------------------------------------------------------ evaluation
def _weights_file(cfg: dict) -> str:
    return baselines.MODEL_FILE if baselines.is_baseline(cfg) else "best.pt"


def _load_model(model_dir: Path, cfg: dict, k: int, device: torch.device) -> tuple[object, str]:
    """Torch checkpoint, or the fitted scikit-learn baseline (a pickle: only ever our own models/ folder)."""
    ckpt = model_dir / _weights_file(cfg)
    if baselines.is_baseline(cfg):
        return joblib.load(ckpt), hashlib.sha256(ckpt.read_bytes()).hexdigest()
    model = build_model(cfg["model"]["name"], k, pretrained=False, dropout=cfg["model"]["dropout"])
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), hashlib.sha256(ckpt.read_bytes()).hexdigest()


def _loader(ds, cfg: dict) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )


def _counterfactual(
    env: EvalEnv,
    model,
    df: pd.DataFrame,
    order: list[str],
    cluster_col: str,
    cfg: dict,
    final: bool,
    temperature,
    threshold,
    rule: str,
    n_boot: int,
    seed: int,
    device,
    dtype,
) -> tuple[dict, pd.DataFrame]:
    """A1 and A2 on the tumor images; adds per-image columns to ``df`` (empty for no-tumor images)."""
    if cfg["data"]["image_variant"] != "zeroed":
        raise ValueError("the counterfactual renders zeroed images; the model was trained on another variant")
    no_idx = order.index("no")
    deciders = {"argmax": decide_argmax}
    if rule == "threshold":
        deciders["threshold"] = lambda p: decide_threshold(p, threshold, no_idx)
    decide, others = deciders[rule], [r for r in deciders if r != rule]
    target, variants = cfx.settings()
    tum = df[df["true_idx"] != no_idx]
    names = tum["image_id"].tolist()
    orig_probs = tum[[f"prob_{c}" for c in order]].to_numpy()
    out = {
        "rule": rule,
        "target_side_px": target,
        "temperature": temperature or 1.0,
        "threshold": threshold if rule == "threshold" else None,
        "definitions": {
            "flip_rate": "share of images predicted tumor on the original that are predicted no tumor on the counterfactual",
            "delta_p_no": "mean of P_cf(no) - P_orig(no)",
            "primary": "non_identity",
            "identity": "padded crop already <= target side, image unchanged",
        },
        "bootstrap": {"cluster_col": cluster_col, "n_resamples": n_boot, "seed": seed},
        "variants": {},
        "other_rules": {r: {"variants": {}} for r in others},
    }
    df = df.copy()
    for name, quality in variants.items():
        ds = env.make_counterfactual_dataset(names, target, quality, final)
        logits, identity, got = predict(model, _loader(ds, cfg), device, dtype)
        assert got == names, "counterfactual order changed"
        probs = apply_temperature(logits, temperature)
        cf_pred = decide(probs)

        def summary(fn: Callable) -> dict:
            d = pd.DataFrame(
                {
                    "class_code": tum["true_label"].to_numpy(),
                    "identity": identity.astype(bool),
                    "orig_is_no": fn(orig_probs) == no_idx,
                    "cf_is_no": fn(probs) == no_idx,
                    "p_no_orig": orig_probs[:, no_idx],
                    "p_no_cf": probs[:, no_idx],
                    cluster_col: tum[cluster_col].to_numpy(),
                }
            )
            if "orig_side_bin" in tum:
                d["scale_bin"] = tum["orig_side_bin"].astype(str).to_numpy()
            return {"jpeg_quality": quality, **cfx.summarize(d, cluster_col, n_boot, seed)}

        out["variants"][name] = summary(decide)
        for r in others:
            out["other_rules"][r]["variants"][name] = summary(deciders[r])
            df.loc[tum.index, f"cf_{name}_pred_{r}"] = [order[i] for i in deciders[r](probs)]
        for i, c in enumerate(order):
            df.loc[tum.index, f"cf_{name}_logit_{c}"] = logits[:, i]
        df.loc[tum.index, f"cf_{name}_prob_no"] = probs[:, no_idx]
        df.loc[tum.index, f"cf_{name}_pred"] = [order[i] for i in cf_pred]
        df.loc[tum.index, "cf_identity"] = identity.astype(float)
    return out, df


def _evaluate(
    env: EvalEnv,
    run_id: str,
    split: str,
    final: bool,
    counterfactual: bool,
    rule: str,
    cfg: dict,
    spec: TaskSpec,
    model,
    ckpt_sha: str,
    temperature,
    threshold,
    n_boot: int,
    device,
    json_path: Path,
    pred_path: Path,
) -> dict:
    order, k, seed, fold = list(spec.order), len(spec.order), int(cfg["seed"]), int(cfg["fold"])
    cluster_col = CLUSTER_COL[split]
    rows = env.load_rows(split, fold, final).reset_index(drop=True)
    excluded = env.load_exclusions()
    n_listed = len(rows)
    n_removed = n_flagged = 0
    if split == "official":  # all rows as released (paper-comparable); excluded ones are only flagged
        n_flagged = int(rows["is_excluded"].astype(bool).sum())
    else:
        bad = rows["basename"].isin(excluded)
        n_removed, rows = int(bad.sum()), rows[~bad].reset_index(drop=True)
    dtype = amp_dtype()
    if baselines.is_baseline(cfg):  # features are computed here, inside the gated call
        n_noisy, names = 0, rows["basename"].tolist()
        y = np.array([order.index(c) for c in rows[spec.label_col]])
        logits = baselines.predict_logits(model, env.baseline_features(cfg, rows, final), k)
    else:
        if spec.name == "plane":
            noisy_rows = rows[rows["plane_label_noisy"].astype(bool)].reset_index(drop=True)
        ds = env.make_dataset(rows, cfg, spec, final)
        n_noisy = len(rows) - len(ds)  # only the plane dataset drops rows (D-019 plane_label_noisy)
        rows = rows.set_index("basename").loc[ds.basenames].reset_index()
        logits, y, names = predict(model, _loader(ds, cfg), device, dtype)
        assert names == ds.basenames, "prediction order changed"
    df = predictions_frame(
        names, y, logits, order, cluster_col, rows[cluster_col], env.sample_info(names, cfg), temperature
    )
    if spec.name == "plane":
        df["tumor_class"] = rows["class_code"].to_numpy()
    if split == "official":
        df["is_excluded"] = rows["is_excluded"].astype(bool).to_numpy()
    y, logits, probs = arrays_from_frame(df, order)

    preds = {"argmax": decide_argmax(probs)}
    rule_set = (
        {"labels": {"argmax": "plain argmax"}, "extra_thresholds": {}}
        if threshold is None
        else load_rule_set(env.models_dir / run_id)
    )
    thresholds = {} if threshold is None else {"threshold": threshold, **rule_set["extra_thresholds"]}
    for name, t in thresholds.items():
        preds[name] = decide_threshold(probs, t, order.index("no"))
        df[f"pred_{name}"] = [order[i] for i in preds[name]]

    ece_raw, bins_raw = ece(apply_temperature(logits), y)
    ece_t, bins_t = ece(probs, y) if temperature else (None, None)
    metrics = {
        "model_run_id": run_id,
        "task": spec.name,
        "class_order": order,
        "model": cfg["model"],
        "checkpoint_sha256": ckpt_sha,
        "fold": fold,
        "split": split,
        "split_label": gate.SPLIT_LABELS.get(split, f"dev fold-{fold} validation"),
        "cluster_col": cluster_col,
        "n_listed": n_listed,
        "n": int(len(df)),
        "n_excluded_removed": n_removed,
        "n_excluded_flagged_kept": n_flagged,
        "n_plane_noisy_dropped": n_noisy,
        "temperature": temperature,
        "threshold": threshold,
        "primary_rule": rule,
        "rule_labels": rule_set["labels"],
        "rule_thresholds": thresholds,
        "bootstrap": {"n_resamples": n_boot, "seed": seed, "level": 0.95},
        "rules": {r: evaluate_rule(df, p, order, cluster_col, spec.name, n_boot, seed) for r, p in preds.items()},
        "ece": {
            "n_bins": len(bins_raw),
            "uncalibrated": ece_raw,
            "uncalibrated_bins": bins_raw,
            "temperature_scaled": ece_t,
            "temperature_scaled_bins": bins_t,
        },
    }
    if spec.name == "tumor4":
        metrics["ece"]["per_plane"] = {
            str(p): {
                "n": int(len(sub)),
                "uncalibrated": ece(
                    apply_temperature(sub[[f"logit_{c}" for c in order]].to_numpy(np.float32)), sub["true_idx"]
                )[0],
                "temperature_scaled": ece(sub[[f"prob_{c}" for c in order]].to_numpy(float), sub["true_idx"])[0]
                if temperature
                else None,
            }
            for p, sub in df.groupby("plane")
        }
    if spec.name == "plane":
        assert len(noisy_rows) == n_noisy, "the plane dataset must drop exactly the noisy-label rows"
        metrics["plane"] = {
            **plane_blocks(df, preds["argmax"], order, cluster_col, n_boot, seed),
            "label_noisy": {
                "n": int(len(noisy_rows)),
                "note": "excluded from every plane metric (D-019)",
                "images": _noisy_predictions(env, model, noisy_rows, order, cfg, final, device, dtype),
            },
        }
    metrics["red_flag_accuracy_ge_99"] = spec.name == "tumor4" and any(
        m["overall"]["panel"]["accuracy"] >= 0.99 for m in metrics["rules"].values()
    )
    saved_val = env.predictions_dir / f"{run_id}_val.parquet"
    if split == "val" and saved_val.exists():  # the training run (or an earlier eval) wrote this: it must be reproduced
        old = pd.read_parquet(saved_val)
        same = old["image_id"].tolist() == names
        metrics["reproduces_saved_val"] = {
            "same_rows": same,
            "max_abs_logit_diff": float(np.abs(old[[f"logit_{c}" for c in order]].to_numpy(float) - logits).max())
            if same
            else None,
        }
    if counterfactual:
        metrics["counterfactual"], df = _counterfactual(
            env, model, df, order, cluster_col, cfg, final, temperature, threshold, rule, n_boot, seed, device, dtype
        )
    env.predictions_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pred_path, index=False)
    task_code = run_id.split("-")[1] if run_id.count("-") == 2 else spec.run_kind
    write_metrics_json(
        json_path,
        run_id=run_id,
        phase=phase_of(run_id, 3),
        task=task_code,
        cfg=cfg,
        metrics=metrics,
        artifacts=[_rel(json_path), _rel(pred_path)],
        split=metrics["split_label"],
    )
    return metrics


def _log_row(run_id: str, split: str, cfg: dict, metrics: dict, json_path: Path) -> str:
    panel = metrics["rules"][metrics["primary_rule"]]["overall"]["panel"]
    b = panel.get("binary_tumor")
    sens_spec = f"{b['sensitivity']:.4f} / {b['specificity']:.4f}" if b else "—"
    git_hash, dirty = git_state()
    rule = metrics["primary_rule"]
    if rule == "threshold":
        rule += f" (t = {metrics['rule_thresholds'][rule]:g})"
    reason = (
        f"final evaluation (--final); n={metrics['n']}; git {git_hash}{'+dirty' if dirty else ''}; rule {rule}: "
        f"macro-F1 {panel['macro_f1']:.4f}, bal-acc {panel['balanced_accuracy']:.4f}, tumor sens/spec {sens_spec}"
    )
    return gate.make_row(
        gate.now(),
        run_id,
        f"{cfg['model']['name']} ({metrics['task']}), trained on dev folds != {metrics['fold']}",
        gate.SPLIT_LABELS[split],
        reason,
        f"`{_rel(json_path)}`",
        "first evaluation (gate)",
    )


def run_eval(
    run_id: str,
    split: str,
    *,
    final: bool = False,
    counterfactual: bool = False,
    rule: str | None = None,
    n_boot: int = 1000,
    env: EvalEnv | None = None,
    tag: str | None = None,
) -> tuple[Path, dict]:
    """Evaluate ``models/<run_id>`` (torch checkpoint or scikit-learn baseline) on ``split``; returns (metrics JSON path, metrics). Raises ``gate.GateError`` when refused."""
    gate.check_request(split, final)  # lock 1, before anything is opened
    if tag and split != "val":
        raise gate.GateError("--tag is for validation dry runs only: a test set has one fixed output name per model")
    env = env or EvalEnv()
    model_dir = env.models_dir / run_id
    if not (model_dir / "config.yaml").is_file():
        raise FileNotFoundError(f"{model_dir} is missing config.yaml")
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
    if not (model_dir / _weights_file(cfg)).is_file():
        raise FileNotFoundError(f"{model_dir} is missing {_weights_file(cfg)}")
    if counterfactual and baselines.is_baseline(cfg):
        raise ValueError("the resolution counterfactual is defined for the torch classifier only")
    spec = task_spec(cfg)
    temperature, threshold = load_calibration(model_dir)
    if spec.name != "tumor4":
        threshold = None
        if counterfactual:
            raise ValueError("the resolution counterfactual is defined for the tumor task only")
    rule = rule or ("threshold" if threshold is not None else "argmax")
    if rule not in ("argmax", "threshold") or (rule == "threshold" and threshold is None):
        raise ValueError(f"rule {rule!r} is not available for {run_id} (threshold: {threshold})")
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_sha = _load_model(
        model_dir, cfg, len(spec.order), device
    )  # everything that can fail early fails before the claim
    suffix = f"{run_id}_{split}" + (f"_{tag}" if tag else "")
    json_path, pred_path = env.metrics_dir / f"{suffix}.json", env.predictions_dir / f"{suffix}.parquet"

    ticket = None
    if final:
        test_pred = [json_path, pred_path]
        ticket = gate.claim(env.experiments_md, run_id, split, test_pred)
    try:
        metrics = _evaluate(
            env,
            run_id,
            split,
            final,
            counterfactual,
            rule,
            cfg,
            spec,
            model,
            ckpt_sha,
            temperature,
            threshold,
            n_boot,
            device,
            json_path,
            pred_path,
        )
    except BaseException as e:
        if ticket:
            gate.replace_row(
                env.experiments_md,
                ticket,
                gate.make_row(
                    gate.now(),
                    run_id,
                    "—",
                    gate.SPLIT_LABELS[split],
                    f"ABORTED ({type(e).__name__}): test rows may have been read; a re-run needs approval",
                    "—",
                    "—",
                ),
            )
        raise
    if ticket:
        gate.replace_row(env.experiments_md, ticket, _log_row(run_id, split, cfg, metrics, json_path))
    return json_path, metrics
