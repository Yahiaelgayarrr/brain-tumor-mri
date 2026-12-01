"""Evaluate one saved U-Net on one split (D-012, D-018; CLAUDE.md L1, L5).

``python -m btmri.eval --task seg --run <run_id> --split {val,internal_test,official,clean_t1,clean_t2} [--final] [--counterfactual]``

Same two locks as the classifier: :mod:`btmri.eval.gate` (``--final`` + one row per run x split, claimed before any test row is
read) and the guarded P2 loaders. One pass saves everything later steps need:

* ``reports/predictions/<run>_<set>_seg.parquet``: per-image metrics, raw (min_area 0) and post-processed (``pp_*``);
* ``reports/predictions/<run>_<set>_seg_masks.npz``: the predicted masks (moved under models/ if over 10 MB);
* ``reports/metrics/<run>_<set>_seg.json``: aggregates and cluster-bootstrap CIs.

``--counterfactual`` (G6; val or internal_test): also predict on the resolution-degraded copy of each tumor image (P3's primary
A1 counterfactual). On internal_test it must be passed in that same ``--final`` call; it cannot be added later without a re-run.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from btmri.data.datasets import SegmentationDataset
from btmri.data.transforms import build_transform
from btmri.eval import counterfactual as cfx
from btmri.eval import gate, runner, seg_metrics
from btmri.eval.bootstrap import cluster_bootstrap
from btmri.eval.seg_predict import CF_PREFIX, THRESHOLD, predict_masks, save_masks
from btmri.models.seg import build_unet
from btmri.train.engine import amp_dtype
from btmri.train.runs import phase_of
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import DOCS, METRICS, MODELS, REPO_ROOT, REPORTS
from btmri.utils.run_meta import git_state
from btmri.utils.seed import set_seed

CF_SPLITS = ("val", "internal_test")  # G6: the hook is for internal-test (val = code-path dry run)
CF_VARIANT = "A1"  # P3's primary counterfactual (pure downscale, no JPEG)
MAX_COMMITTED_BYTES = 10 * 1024 * 1024  # CLAUDE.md §9
RED_FLAG_DICE = 0.95  # CLAUDE.md L8 (A16)
SEG_META = "seg_meta.json"  # written by training: tertile cut-points (G8)
POSTPROCESS = "postprocess.json"  # written after the min-area choice on val: {"min_area": N}
BRAIN_SOURCES = ("nonzero", "zeroed_frac")
PP = "pp_"


def brain_area(rows: pd.DataFrame, cfg: dict, source: str) -> np.ndarray:
    """Brain area in px of the 256x256 image (G11: no brain mask is stored).

    ``nonzero``: non-zero pixels of the processed zeroed image; ``zeroed_frac``: 65536·(1 - zeroed_px_frac).
    ``rows`` needs basename, processed_z_path, zeroed_px_frac.
    """
    if source not in BRAIN_SOURCES:
        raise ValueError(f"eval.brain_area_source must be one of {BRAIN_SOURCES}")
    if source == "zeroed_frac":
        return float(cfg["standardize"]["out_size"]) ** 2 * (1.0 - rows["zeroed_px_frac"].to_numpy(float))
    out = []
    for p in rows["processed_z_path"]:
        img = cv2.imread(str(repo_path(p)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(p)
        out.append(np.count_nonzero(img))
    return np.asarray(out, float)


def seg_sample_info(basenames: list[str], cfg: dict) -> pd.DataFrame:
    """Per-image context for the prediction table, for exactly these images (index = basename, same order)."""
    cols = [
        "basename",
        "class_code",
        "plane_code",
        "split_group",
        "split_group_all",
        "orig_crop_side_px",
        "processed_z_path",
        "zeroed_px_frac",
    ]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=cols)
    meta = meta[meta["basename"].isin(set(basenames))].set_index("basename", drop=False).loc[list(basenames)]
    out = meta[["class_code", "split_group", "split_group_all", "orig_crop_side_px"]].copy()
    out.insert(1, "plane", meta["plane_code"])
    out["brain_area_px"] = brain_area(meta, cfg, cfg["eval"]["brain_area_source"])
    return out


def make_seg_dataset(rows: pd.DataFrame, cfg: dict, final: bool):
    """Every row of the split, tumor and no-tumor (the no-tumor ones answer the healthy-brain question)."""
    return SegmentationDataset(rows, cfg, build_transform(cfg, train=False), include_empty=True, final=final)


def make_cf_dataset(basenames: list[str], target_side: int, jpeg_quality: int | None, final: bool):
    return cfx.CounterfactualDataset(basenames, target_side, jpeg_quality, final=final)


@dataclass
class SegEvalEnv:
    """Locations and data sources. The CLI always uses the defaults: there is no flag that redirects the test-set log."""

    experiments_md: Path = DOCS / "03_EXPERIMENTS.md"
    models_dir: Path = MODELS
    metrics_dir: Path = METRICS
    predictions_dir: Path = REPORTS / "predictions"
    load_rows: Callable = field(default=runner.load_rows)
    load_exclusions: Callable = field(default=runner.load_exclusions)
    make_dataset: Callable = field(default=make_seg_dataset)
    make_cf_dataset: Callable = field(default=make_cf_dataset)
    sample_info: Callable = field(default=seg_sample_info)
    max_masks_bytes: int = MAX_COMMITTED_BYTES


def _rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _loader(ds, cfg: dict) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )


def configured_min_area(model_dir: Path, cfg: dict) -> tuple[int, str]:
    """(min component area, where it came from): postprocess.json once it has been chosen on val, else the config value."""
    p = Path(model_dir) / POSTPROCESS
    if p.is_file():
        return int(json.loads(p.read_text())["min_area"]), POSTPROCESS
    return int(cfg["eval"]["min_area"]), "config eval.min_area"


def prediction_table(
    names: list[str], preds: np.ndarray, gts: np.ndarray, info: pd.DataFrame, min_area: int
) -> pd.DataFrame:
    """One row per image: context, raw per-image record, and the same record after small-component removal (``pp_*``)."""
    info = info.loc[names]
    rows = []
    for i, (name, r) in enumerate(zip(names, info.itertuples())):
        is_tumor = r.class_code != "no"
        raw = seg_metrics.per_image_record(preds[i], gts[i], is_tumor, r.brain_area_px, 0)
        pp = (
            raw
            if min_area <= 1
            else seg_metrics.per_image_record(preds[i], gts[i], is_tumor, r.brain_area_px, min_area)
        )
        rows.append(
            {
                "image_id": name,
                "class_code": r.class_code,
                "plane": r.plane,
                "is_tumor": is_tumor,
                "split_group": r.split_group,
                "split_group_all": r.split_group_all,
                "orig_crop_side_px": r.orig_crop_side_px,
                "brain_area_px": float(r.brain_area_px),
                "gt_area": raw["gt_area"],
                **{k: raw[k] for k in seg_metrics.RECORD_FIELDS},
                **{PP + k: pp[k] for k in seg_metrics.RECORD_FIELDS},
                "min_area": int(min_area),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ confidence intervals
def _tumor_stats(prefix: str) -> Callable[[pd.DataFrame], dict[str, float]]:
    def fn(d: pd.DataFrame) -> dict[str, float]:
        di, io = d[prefix + "dice"].to_numpy(float), d[prefix + "iou"].to_numpy(float)
        return {
            "mean_dice": float(di.mean()),
            "median_dice": float(np.median(di)),
            "mean_iou": float(io.mean()),
            "median_iou": float(np.median(io)),
        }

    return fn


def _no_tumor_stats(prefix: str) -> Callable[[pd.DataFrame], dict[str, float]]:
    def fn(d: pd.DataFrame) -> dict[str, float]:
        return {
            "fp_rate": float(d[prefix + "is_fp"].to_numpy(float).mean()),
            "mean_false_area_px_all": float(d[prefix + "false_area_px"].mean()),
            "mean_false_area_pct_brain_all": float(d[prefix + "false_area_pct_brain"].mean()),
        }

    return fn


def confidence_intervals(
    df: pd.DataFrame, cluster_col: str, cutpoints: list[float], prefix: str, n_boot: int, seed: int
) -> dict:
    """95% cluster-bootstrap CIs (whole split groups are resampled) for the headline numbers and every breakdown."""
    t, h = df[df["is_tumor"]], df[~df["is_tumor"]]

    def ci(sub: pd.DataFrame, fn: Callable) -> dict:
        if not len(sub):
            return {"n": 0}
        return {
            "n": int(len(sub)),
            "n_clusters": int(sub[cluster_col].nunique()),
            **cluster_bootstrap(fn, sub, cluster_col, n_boot, seed),
        }

    def miou(d: pd.DataFrame) -> dict[str, float]:
        m = seg_metrics.weighted_miou(d, prefix)
        return {k: m[k] for k in ("per_image_weighted_miou", "pooled_pixel_weighted_miou")}

    bins = t["gt_area"].map(lambda a: seg_metrics.size_tertile(a, cutpoints))
    return {
        "cluster_col": cluster_col,
        "n_resamples": n_boot,
        "seed": seed,
        "level": 0.95,
        "tumor": {
            "overall": ci(t, _tumor_stats(prefix)),
            "per_class": {str(c): ci(s, _tumor_stats(prefix)) for c, s in t.groupby("class_code")},
            "per_plane": {str(p): ci(s, _tumor_stats(prefix)) for p, s in t.groupby("plane")},
            "per_size_tertile": {b: ci(t[bins == b], _tumor_stats(prefix)) for b in seg_metrics.TERTILES},
        },
        "no_tumor": {"overall": ci(h, _no_tumor_stats(prefix))},
        "brisc_weighted_miou": ci(t, miou),
    }


# ------------------------------------------------------------------ G6 resolution counterfactual
def counterfactual_columns(
    env: SegEvalEnv,
    model,
    df: pd.DataFrame,
    gts: dict[str, np.ndarray],
    cfg: dict,
    cluster_col: str,
    final: bool,
    min_area: int,
    n_boot: int,
    seed: int,
    device,
    dtype,
) -> tuple[pd.DataFrame, dict, dict]:
    """Re-predict each tumor image after degrading it to the no-tumor source's typical resolution.

    Same geometry as the processed image, so the ground-truth mask is unchanged. Images already at or below the target side are
    unchanged ("identity"): they get ``cf_identity`` True and no cf values, as in P3. Returns (table, summary, cf masks).
    """
    if cfg["data"]["image_variant"] != "zeroed":
        raise ValueError("the counterfactual renders zeroed images; the model was trained on another variant")
    target, variants = cfx.settings()
    tumor = df[df["is_tumor"]]
    names = tumor["image_id"].tolist()
    ds = env.make_cf_dataset(names, target, variants[CF_VARIANT], final)
    preds, _, got, _, identity = predict_masks(model, _loader(ds, cfg), device, dtype)
    assert got == names, "counterfactual order changed"
    df = df.copy()
    for col in (
        "cf_identity",
        "cf_pred_area",
        "cf_dice",
        "cf_iou",
        "cf_empty",
        "cf_pp_pred_area",
        "cf_pp_dice",
        "cf_pp_iou",
        "cf_pp_empty",
    ):
        df[col] = np.nan
    masks: dict[str, np.ndarray] = {}
    for idx, name, pred, same in zip(tumor.index, names, preds, identity):
        df.at[idx, "cf_identity"] = float(bool(same))
        if same:
            continue
        gt = gts[name]
        for prefix, area in (("cf_", 0), ("cf_pp_", min_area)):
            p = seg_metrics.remove_small_components(pred, area)
            df.at[idx, prefix + "pred_area"] = float(p.sum())
            df.at[idx, prefix + "dice"] = seg_metrics.dice(p, gt)
            df.at[idx, prefix + "iou"] = seg_metrics.iou(p, gt)
            df.at[idx, prefix + "empty"] = float(not p.any())
        masks[name] = pred
    sub = df[df["cf_identity"] == 0.0]
    summary = {
        "variant": CF_VARIANT,
        "target_side_px": target,
        "n_tumor": int(len(tumor)),
        "n_identity": int(len(tumor) - len(sub)),
        "n_non_identity": int(len(sub)),
        "primary": "non_identity",
    }
    for name, (orig, cf) in {"raw": ("", "cf_"), "post_processed": (PP, "cf_pp_")}.items():
        if not len(sub):
            continue

        def fn(d: pd.DataFrame, orig=orig, cf=cf) -> dict[str, float]:
            return {
                "mean_dice_original": float(d[orig + "dice"].mean()),
                "mean_dice_counterfactual": float(d[cf + "dice"].mean()),
                "delta_mean_dice": float((d[cf + "dice"] - d[orig + "dice"]).mean()),
                "share_empty_original": float((d[orig + "pred_area"] == 0).mean()),
                "share_empty_counterfactual": float(d[cf + "empty"].mean()),
            }

        summary[name] = cluster_bootstrap(fn, sub, cluster_col, n_boot, seed)
    return df, summary, masks


# ------------------------------------------------------------------ evaluation
def _store_masks(env: SegEvalEnv, run_id: str, stem: str, masks: dict[str, np.ndarray]) -> tuple[Path, int]:
    """Save next to the predictions; a file over the git limit goes under models/<run>/preds/ (git-ignored) instead."""
    path = save_masks(env.predictions_dir / f"{stem}_masks.npz", masks)
    size = path.stat().st_size
    if size > env.max_masks_bytes:
        dest = env.models_dir / run_id / "preds" / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, dest)
        path = dest
    return path, size


def _evaluate(
    env: SegEvalEnv,
    run_id: str,
    split: str,
    final: bool,
    counterfactual: bool,
    cfg: dict,
    seg_meta: dict,
    model,
    ckpt_sha: str,
    min_area: int,
    min_area_source: str,
    n_boot: int,
    device,
    json_path: Path,
    pred_path: Path,
    stem: str,
    pp_sha: str | None,
) -> dict:
    seed, fold = int(cfg["seed"]), int(cfg["fold"])
    cluster_col = runner.CLUSTER_COL[split]
    rows = env.load_rows(split, fold, final).reset_index(drop=True)
    excluded = env.load_exclusions()
    n_listed, n_removed, n_flagged = len(rows), 0, 0
    flags: dict[str, bool] = {}
    if split == "official":  # all rows as released (paper-comparable); excluded ones are only flagged
        flags = dict(zip(rows["basename"], rows["is_excluded"].astype(bool)))
        n_flagged = sum(flags.values())
    else:
        bad = rows["basename"].isin(excluded)
        n_removed, rows = int(bad.sum()), rows[~bad].reset_index(drop=True)
    ds = env.make_dataset(rows, cfg, final)
    if len(ds) != len(rows):
        raise RuntimeError(f"the segmentation dataset dropped rows ({len(ds)} of {len(rows)})")
    dtype = amp_dtype()
    preds, gts, names, _, _ = predict_masks(model, _loader(ds, cfg), device, dtype)
    assert names == ds.basenames, "prediction order changed"
    df = prediction_table(names, preds, gts, env.sample_info(names, cfg), min_area)
    if split == "official":
        df["is_excluded"] = [flags[n] for n in names]
    masks = dict(zip(names, preds))
    cutpoints = seg_meta["size_tertile_cutpoints_px"]
    metrics = {
        "model_run_id": run_id,
        "task": "seg",
        "label": cfg.get("label"),
        "model": cfg["model"],
        "checkpoint_sha256": ckpt_sha,
        "postprocess_sha256": pp_sha,
        "fold": fold,
        "split": split,
        "split_label": gate.SPLIT_LABELS.get(split, f"dev fold-{fold} validation"),
        "cluster_col": cluster_col,
        "n_listed": n_listed,
        "n": int(len(df)),
        "n_tumor": int(df["is_tumor"].sum()),
        "n_no_tumor": int((~df["is_tumor"]).sum()),
        "n_excluded_removed": n_removed,
        "n_excluded_flagged_kept": n_flagged,
        "n_tumor_with_empty_gt": int((df["is_tumor"] & (df["gt_area"] == 0)).sum()),
        "sigmoid_threshold": THRESHOLD,
        "min_area": min_area,
        "min_area_source": min_area_source,
        "brain_area_source": cfg["eval"]["brain_area_source"],
        "size_tertiles": seg_meta,
        "raw": seg_metrics.aggregate(df, cutpoints),
        "post_processed": seg_metrics.aggregate(df, cutpoints, PP),
        "ci95_raw": confidence_intervals(df, cluster_col, cutpoints, "", n_boot, seed),
        "ci95_post_processed": confidence_intervals(df, cluster_col, cutpoints, PP, n_boot, seed),
    }
    metrics["red_flag_mean_dice_ge_95"] = bool(
        any(metrics[k]["tumor"]["overall"]["dice"]["mean"] >= RED_FLAG_DICE for k in ("raw", "post_processed"))
    )
    if counterfactual:
        df, metrics["counterfactual"], cf_masks = counterfactual_columns(
            env, model, df, dict(zip(names, gts)), cfg, cluster_col, final, min_area, n_boot, seed, device, dtype
        )
        masks.update({CF_PREFIX + k: v for k, v in cf_masks.items()})
    env.predictions_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pred_path, index=False)
    masks_path, masks_bytes = _store_masks(env, run_id, stem, masks)
    metrics["masks"] = {
        "path": _rel(masks_path),
        "bytes": masks_bytes,
        "n_masks": len(masks),
        "format": "np.packbits per image, savez_compressed",
    }
    metrics["predictions_bytes"] = pred_path.stat().st_size
    write_metrics_json(
        json_path,
        run_id=run_id,
        phase=phase_of(run_id, 4),
        task="SEG",
        cfg=cfg,
        metrics=metrics,
        artifacts=[_rel(json_path), _rel(pred_path), _rel(masks_path)],
        split=metrics["split_label"],
    )
    return metrics


def _log_row(run_id: str, split: str, cfg: dict, metrics: dict, json_path: Path) -> str:
    m = metrics["post_processed"]
    git_hash, dirty = git_state()
    reason = (
        f"final evaluation (--final); n={metrics['n']} ({metrics['n_tumor']} tumor); git {git_hash}{'+dirty' if dirty else ''}; "
        f"min_area {metrics['min_area']}: mean Dice {m['tumor']['overall']['dice']['mean']:.4f}, mean IoU {m['tumor']['overall']['iou']['mean']:.4f}, "
        f"no-tumor FP rate {m['no_tumor']['overall']['fp_rate']:.4f}"
        + ("; with resolution counterfactual" if "counterfactual" in metrics else "")
    )
    return gate.make_row(
        gate.now(),
        run_id,
        f"U-Net {cfg['model']['encoder']} (seg), trained on dev folds != {metrics['fold']}",
        gate.SPLIT_LABELS[split],
        reason,
        f"`{_rel(json_path)}`",
        "first evaluation (gate)",
    )


def run_seg_eval(
    run_id: str,
    split: str,
    *,
    final: bool = False,
    counterfactual: bool = False,
    tag: str | None = None,
    n_boot: int = 1000,
    env: SegEvalEnv | None = None,
) -> tuple[Path, dict]:
    """Evaluate ``models/<run_id>/best.pt`` on ``split``; returns (metrics JSON path, metrics). Raises ``gate.GateError`` when refused."""
    gate.check_request(split, final)  # lock 1, before anything is opened
    if tag and split != "val":
        raise gate.GateError("--tag is for validation dry runs only: a test set has one fixed output name per model")
    if counterfactual and split not in CF_SPLITS:
        raise ValueError(f"the segmentation counterfactual is defined for {CF_SPLITS} only")
    env = env or SegEvalEnv()
    model_dir = env.models_dir / run_id
    for f in ("config.yaml", "best.pt", SEG_META):
        if not (model_dir / f).is_file():
            raise FileNotFoundError(f"{model_dir} is missing {f}")
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
    if cfg["task"] != "seg":
        raise ValueError(f"{run_id} is not a segmentation run (task {cfg['task']!r}); use --task cls")
    if float(cfg["eval"]["threshold"]) != THRESHOLD:
        raise ValueError(f"the sigmoid threshold is fixed at {THRESHOLD} (D-012)")
    seg_meta = json.loads((model_dir / SEG_META).read_text())
    min_area, min_area_source = configured_min_area(model_dir, cfg)
    set_seed(int(cfg["seed"]))
    if not cfg["train"]["deterministic"]:
        torch.use_deterministic_algorithms(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = model_dir / "best.pt"
    model = build_unet(cfg["model"], pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"])
    model = model.to(device).eval()  # everything that can fail early fails before the claim
    ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    pp_file = model_dir / POSTPROCESS
    pp_sha = hashlib.sha256(pp_file.read_bytes()).hexdigest() if pp_file.is_file() else None
    stem = f"{run_id}_{split}" + (f"_{tag}" if tag else "") + "_seg"
    json_path, pred_path = env.metrics_dir / f"{stem}.json", env.predictions_dir / f"{stem}.parquet"

    ticket = None
    if final:
        outputs = [
            json_path,
            pred_path,
            env.predictions_dir / f"{stem}_masks.npz",
            model_dir / "preds" / f"{stem}_masks.npz",
        ]
        ticket = gate.claim(env.experiments_md, run_id, split, outputs)
    try:
        metrics = _evaluate(
            env,
            run_id,
            split,
            final,
            counterfactual,
            cfg,
            seg_meta,
            model,
            ckpt_sha,
            min_area,
            min_area_source,
            n_boot,
            device,
            json_path,
            pred_path,
            stem,
            pp_sha,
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
