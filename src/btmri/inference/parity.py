"""P6-APP-001: does ``predict()`` reproduce the saved fold-0 validation outputs? Inference only (CLAUDE.md L1, L5).

``python -m btmri.inference.parity --config configs/p6_inference.yaml``

For every fold-0 validation image, starting from the raw file: preprocessing against the saved P2 PNGs, classifier and plane
probabilities against the saved P3 predictions, segmenter masks against the saved P4 masks, and the inverse mapping on the raw
ground-truth masks. Writes ``p6_parity.json`` and ``p6_inverse_mapping_check.png``.

Scope (A22): ``predict()`` fills each model's reference batch with copies of the image. The primary checks cover the images whose
saved output was computed in a FULL reference batch. The few images of each reference's smaller last batch are verified at that
batch size and reported separately. The other precision and batching modes are always recorded as diagnostics. The script exits
with code 2 if a check fails: nothing is adjusted here to make a check pass.
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from btmri.eval.calibration import apply_temperature
from btmri.eval.metrics import decide_threshold
from btmri.eval.seg_metrics import remove_small_components
from btmri.eval.seg_predict import binarize_logits, load_masks
from btmri.inference.mapping import geometry_row, mask_to_original
from btmri.inference.models import LoadedModels, load_models
from btmri.inference.predict import (
    _forward,
    _tensor,
    classify_processed,
    gradcam_processed,
    plane_processed,
    predict,
    rotations,
    segment_processed,
)
from btmri.inference.preprocess import Processed, load_upload, preprocess_gray
from btmri.preprocessing.standardize import dice_iou, load_gray, load_mask, standardize_one, to_original_coords
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.xai import gradcam, model_io

CLASS_TITLE = {"gl": "glioma", "me": "meningioma", "pi": "pituitary"}
GT_COLOUR, PRED_COLOUR = "#E69F00", "#56B4E9"  # Okabe-Ito orange / sky blue (colour-blind safe)


# ------------------------------------------------------------------ rows
def val_rows(cfg: dict) -> pd.DataFrame:
    """Fold-0 validation rows with their paths. Asserts every one is a dev row of that fold and on neither held-out list.

    The two name lists are read only for those assertions; no held-out image, label or mask is opened.
    """
    pc = cfg["parity"]
    folds = pd.read_csv(repo_path(pc["folds_csv"]))
    names = folds.loc[folds["fold"] == pc["fold"], "basename"].tolist()
    held_out = set(pd.read_csv(repo_path(pc["internal_test_csv"]), usecols=["basename"])["basename"])
    excluded = set(pd.read_csv(repo_path(pc["exclusions_csv"]), usecols=["basename"])["basename"])
    assert len(names) == len(set(names)) == pc["expected_n"], (
        f"fold-{pc['fold']} has {len(names)} rows, expected {pc['expected_n']}"
    )
    assert not set(names) & held_out, "a held-out image is in the validation list"
    assert not set(names) & excluded, "an excluded image is in the validation list"
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    meta = meta[meta["basename"].isin(set(names))].set_index("basename", drop=False).loc[names]
    assert (meta["role"] == "dev").all() and (meta["fold"] == pc["fold"]).all(), (
        "rows are not dev rows of the validation fold"
    )
    return meta


def allowed_images(meta: pd.DataFrame) -> list[Path]:
    """Every processed PNG this run may open with cv2: these rows' crops, zeroed crops and processed masks."""
    cols = [*meta["processed_path"], *meta["processed_z_path"], *meta["mask_path"].dropna()]
    return [repo_path(p) for p in cols]


def _png(path: str) -> np.ndarray:
    img = cv2.imread(str(repo_path(path)), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


# ------------------------------------------------------------------ the fixed parity-test set
PER_CLASS = 6


def reference_order(meta: pd.DataFrame, key: str, cfg: dict) -> list[str]:
    """The order in which the saved reference was computed (it fixes which images shared a batch)."""
    if key == "cls":
        return meta["basename"].tolist()
    return pd.read_parquet(repo_path(cfg["parity"]["reference"]["plane"]))["image_id"].tolist()


def split_batches(order: list[str], batch: int) -> tuple[list[str], list[str]]:
    """The images of the full reference batches, and the rest."""
    full = len(order) // batch * batch
    return order[:full], order[full:]


def fixed_names(meta: pd.DataFrame, cfg: dict) -> list[str]:
    """Evenly spaced over each class's sorted basenames, among images whose reference batches were full (A22 primary scope):
    deterministic, not chosen by outcome."""
    pool = set(split_batches(reference_order(meta, "cls", cfg), 32)[0]) & set(
        split_batches(reference_order(meta, "plane", cfg), 32)[0]
    )
    out = []
    for c in ("gl", "me", "pi", "no"):
        names = sorted(n for n in meta.loc[meta["class_code"] == c, "basename"] if n in pool)
        out += [names[i] for i in np.linspace(0, len(names) - 1, PER_CLASS).round().astype(int)]
    return out


# ------------------------------------------------------------------ comparisons
def prob_stats(mine: np.ndarray, ref: np.ndarray, tolerance: float) -> dict:
    """Per-image max |dp| over the classes, summarized over images; argmax agreement."""
    d = np.abs(mine - ref).max(axis=1)
    return {
        "n": int(len(d)),
        "max_abs_dp": float(d.max()),
        "p99_abs_dp": float(np.quantile(d, 0.99)),
        "median_abs_dp": float(np.median(d)),
        "n_images_above_tolerance": int((d > tolerance).sum()),
        "n_argmax_agree": int((mine.argmax(1) == ref.argmax(1)).sum()),
        "pass": bool(d.max() <= tolerance),
    }


def with_decisions(stats: dict, mine: np.ndarray, ref_decision: np.ndarray, m: LoadedModels) -> dict:
    """Add A15 decision agreement against the saved decisions."""
    got = np.array(m.class_order)[decide_threshold(mine, m.threshold, m.no_idx)]
    tumor_mine, tumor_ref = got != "no", ref_decision != "no"
    return {
        **stats,
        "n_decision_agree": int((got == ref_decision).sum()),
        "n_tumor_vs_no_tumor_flips": int((tumor_mine != tumor_ref).sum()),
    }


def dice_stats(dice: np.ndarray, names: list[str], tolerance: float) -> dict:
    worst = np.argsort(dice)[:5]
    return {
        "n": int(len(dice)),
        "min_dice": float(dice.min()),
        "mean_dice": float(dice.mean()),
        "n_identical": int((dice == 1.0).sum()),
        "n_below_tolerance": int((dice < tolerance).sum()),
        "worst": [{"image_id": names[i], "dice": float(dice[i])} for i in worst if dice[i] < 1.0],
        "pass": bool(dice.min() >= tolerance),
    }


# ------------------------------------------------------------------ batched modes (diagnostics)
@torch.no_grad()
def batched(
    model: torch.nn.Module, images: list[np.ndarray], m: LoadedModels, batch: int, amp: torch.dtype | None
) -> torch.Tensor:
    """Outputs of ``model`` for ``images`` in consecutive batches of ``batch`` (the way the evaluation loaders ran them)."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.cat([_tensor(img, m) for img in images[i : i + batch]])
        with nullcontext() if amp is None else torch.autocast(m.device.type, dtype=amp):
            out.append(model(x).float().cpu())
    return torch.cat(out)


def classifier_modes(
    images: list[np.ndarray], ref: np.ndarray, ref_decision: np.ndarray, m: LoadedModels, cfg: dict, batch: int
) -> dict:
    """The same images through the classifier in several precision / batching modes, each against the reference."""
    tol = cfg["parity"]["prob_tolerance"]

    def row(logits: torch.Tensor) -> dict:
        probs = apply_temperature(logits.numpy(), m.temperature)
        return with_decisions(prob_stats(probs, ref, tol), probs, ref_decision, m)

    out = {
        f"bf16_batch{batch}_reference_order": row(batched(m.classifier, images, m, batch, m.amp)),
        "bf16_batch1": row(batched(m.classifier, images, m, 1, m.amp)),
        "fp32_batch1_tf32_default": row(batched(m.classifier, images, m, 1, None)),
        f"fp32_batch{batch}_tf32_default": row(batched(m.classifier, images, m, batch, None)),
    }
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        one = batched(m.classifier, images, m, 1, None)
        many = batched(m.classifier, images, m, batch, None)
    finally:
        torch.backends.cudnn.allow_tf32 = previous
    out["fp32_batch1_tf32_off"], out[f"fp32_batch{batch}_tf32_off"] = row(one), row(many)
    out["tf32_off_batch1_vs_batch_max_abs_dp"] = float(
        np.abs(apply_temperature(one.numpy(), m.temperature) - apply_temperature(many.numpy(), m.temperature)).max()
    )
    cpu = load_models("cpu")
    alone = batched(cpu.classifier, images, cpu, 1, None)
    out["cpu_fp32_batch1"] = row(alone)
    out["cpu_fp32_by_reference_confidence"] = by_confidence(
        apply_temperature(alone.numpy(), m.temperature), ref, ref_decision, m
    )
    sample = evenly_spaced(
        len(images), cfg["parity"]["slot_check_n"]
    )  # CPU predict() runs the four rotations as a batch
    mine = np.stack([classify_processed(images[i], cpu) for i in sample])
    out["cpu_predict_mode_vs_batch1_max_abs_dp"] = float(
        np.abs(mine - apply_temperature(alone[sample].numpy(), cpu.temperature)).max()
    )
    return out


def by_confidence(probs: np.ndarray, ref: np.ndarray, ref_decision: np.ndarray, m: LoadedModels) -> list[dict]:
    """Which images are precision-sensitive: fp32 against the bf16 reference, grouped by the reference's highest probability."""
    confidence, diff = ref.max(axis=1), np.abs(probs - ref).max(axis=1)
    differs = np.array(m.class_order)[decide_threshold(probs, m.threshold, m.no_idx)] != ref_decision
    rows = []
    for lo, hi in ((0.0, 0.6), (0.6, 0.9), (0.9, 0.99), (0.99, 1.01)):
        s = (confidence >= lo) & (confidence < hi)
        rows.append(
            {
                "reference_max_prob_from": lo,
                "reference_max_prob_below": min(hi, 1.0),
                "n": int(s.sum()),
                "median_abs_dp": float(np.median(diff[s])) if s.any() else None,
                "max_abs_dp": float(diff[s].max()) if s.any() else None,
                "n_decisions_differ": int(differs[s].sum()),
            }
        )
    return rows


def evenly_spaced(n: int, k: int) -> list[int]:
    """``k`` deterministic positions spread over ``range(n)``."""
    return [int(i) for i in np.linspace(0, n - 1, k).round()]


def slot_independence(images: list[np.ndarray], cfg: dict, m: LoadedModels) -> dict:
    """Does the upright result in slot 0 depend on what fills the other slots? Copies vs predict()'s layout vs all rotations."""
    pc, size = cfg["parity"], m.batch["classifier"]
    diffs = {"copies_vs_predict_layout": 0.0, "copies_vs_all_other_slots_rotated": 0.0}
    for i in evenly_spaced(len(images), pc["slot_check_n"]):
        x = images[i]
        turned = rotations(x)
        layouts = {"copies": [x], "predict": turned, "rotated": [x] + [turned[1 + j % 3] for j in range(size - 1)]}
        probs = {
            k: apply_temperature(_forward(m.classifier, v, size, m)[:1].numpy(), m.temperature)
            for k, v in layouts.items()
        }
        for key, other in (("copies_vs_predict_layout", "predict"), ("copies_vs_all_other_slots_rotated", "rotated")):
            diffs[key] = max(diffs[key], float(np.abs(probs["copies"] - probs[other]).max()))
    return {
        "n_images": pc["slot_check_n"],
        "batch": size,
        "tolerance": pc["slot_tolerance"],
        "max_abs_dp": diffs,
        "pass": bool(max(diffs.values()) <= pc["slot_tolerance"]),
    }


def latency_check(meta: pd.DataFrame, cfg: dict, m: LoadedModels) -> dict:
    """Median wall time of a warm predict() call on the GPU, model loading excluded."""
    pc = cfg["parity"]
    paths = [repo_path(pc["raw_dir"]) / meta["rel_path"].iat[i] for i in evenly_spaced(len(meta), pc["latency_n"])]
    predict(paths[0], device=m.device.type)  # warm-up, not counted
    wall, stages = [], []
    for path in paths:
        start = time.perf_counter()
        out = predict(path, device=m.device.type)
        wall.append((time.perf_counter() - start) * 1000.0)
        stages.append(out["latency_ms"])
    median = float(np.median(wall))
    return {
        "device": m.device.type,
        "gpu": torch.cuda.get_device_name(0),
        "n_images": len(paths),
        "batch": dict(m.batch),
        "median_ms": median,
        "min_ms": float(min(wall)),
        "max_ms": float(max(wall)),
        "median_ms_per_stage": {k: float(np.median([s[k] for s in stages])) for k in stages[0]},
        "limit_ms": pc["latency_limit_ms"],
        "pass": bool(median <= pc["latency_limit_ms"]),
    }


def full_batch_count(n: int, batch: int) -> int:
    """How many of ``n`` reference rows (in reference order) were computed in a full batch."""
    return n // batch * batch


# ------------------------------------------------------------------ main passes
def per_image_pass(meta: pd.DataFrame, cfg: dict, m: LoadedModels) -> dict:
    """Every image from its raw file through the predict() internals and through predict() itself."""
    raw_dir = repo_path(cfg["parity"]["raw_dir"])
    keys = (
        "processed",
        "probs",
        "plane",
        "seg_raw",
        "seg_post",
        "pp_diff_z",
        "pp_diff_unzeroed",
        "geometry_ok",
        "predict_dp",
        "predict_mask_equal",
        "predict_tumor",
    )
    out: dict[str, list] = {k: [] for k in keys}
    start = time.perf_counter()
    for i, r in enumerate(meta.itertuples()):
        path = raw_dir / r.rel_path
        proc = preprocess_gray(load_upload(path), m.preprocess_params)
        out["processed"].append(proc.processed)
        out["pp_diff_z"].append(int(np.abs(proc.processed.astype(int) - _png(r.processed_z_path)).max()))
        out["pp_diff_unzeroed"].append(int(np.abs(proc.unzeroed.astype(int) - _png(r.processed_path)).max()))
        out["geometry_ok"].append(
            proc.crop_box == (r.crop_x0, r.crop_y0, r.crop_x1, r.crop_y1)
            and proc.fallback == bool(r.fallback)
            and tuple(proc.pad[k] for k in ("top", "bottom", "left", "right"))
            == (r.pad_top, r.pad_bottom, r.pad_left, r.pad_right)
            and abs(proc.scale - r.scale) < 1e-12
        )
        probs = classify_processed(proc.processed, m)
        seg = segment_processed(proc.processed, m)
        out["probs"].append(probs)
        out["plane"].append(plane_processed(proc.processed, m))
        out["seg_raw"].append(seg.raw)
        out["seg_post"].append(seg.mask)
        full = predict(path, device=m.device.type)
        tumor = full["detection"]["tumor"]
        out["predict_tumor"].append(tumor)
        out["predict_dp"].append(
            float(np.abs(np.array([full["classification"]["probabilities"][c] for c in m.class_order]) - probs).max())
        )
        expected = seg.mask if tumor else np.zeros_like(seg.mask)
        out["predict_mask_equal"].append(bool(np.array_equal(full["segmentation"]["mask_processed"] > 0, expected)))
        if i == 19:
            eta = (time.perf_counter() - start) / 20 * len(meta)
            print(f"ETA about {eta / 60:.1f} min for the per-image pass ({len(meta)} images)", flush=True)
    return out


def inverse_mapping_pass(meta: pd.DataFrame, cfg: dict, m: LoadedModels) -> dict:
    """Raw ground-truth mask -> the P2 forward transform -> back to the original: how much does the round trip move it?"""
    raw_dir = repo_path(cfg["parity"]["raw_dir"])
    tumor = meta[meta["class_code"] != "no"]
    rows = {"this_inverse": [], "plain_nearest_p2_to_original_coords": []}
    forward_differs = 0
    for r in tumor.itertuples():
        gray, gt = load_gray(raw_dir / r.rel_path), load_mask(raw_dir / r.mask_rel_path)
        small = standardize_one(gray, gt, m.preprocess_params)["mask"] > 0
        forward_differs += int(not np.array_equal(small, _png(r.mask_path) > 127))
        proc: Processed = preprocess_gray(load_upload(raw_dir / r.rel_path), m.preprocess_params)
        back = {
            "this_inverse": mask_to_original(small, proc),
            "plain_nearest_p2_to_original_coords": to_original_coords(
                geometry_row(proc), mask=small, orig_hw=gray.shape
            ),
        }
        centre = np.argwhere(gt).mean(axis=0)
        for name, b in back.items():
            err = float(np.linalg.norm(np.argwhere(b).mean(axis=0) - centre)) if b.any() else float("nan")
            rows[name].append((dice_iou(gt, b)[0], err, proc.square_side))
    out = {
        "n_tumor_images": int(len(tumor)),
        "n_forward_masks_differing_from_saved": forward_differs,
        "definition": "Dice and centroid distance (original pixels) between the raw ground-truth mask and mask -> P2 forward -> inverse",
    }
    for name, values in rows.items():
        a = np.array(values)
        err = a[:, 1][~np.isnan(a[:, 1])]
        out[name] = {
            "dice_min": float(a[:, 0].min()),
            "dice_median": float(np.median(a[:, 0])),
            "dice_mean": float(a[:, 0].mean()),
            "centroid_error_px_median": float(np.median(err)),
            "centroid_error_px_p95": float(np.quantile(err, 0.95)),
            "centroid_error_px_max": float(err.max()),
            "n_lost": int(np.isnan(a[:, 1]).sum()),
        }
    out["square_side_px"] = {"min": int(a[:, 2].min()), "median": float(np.median(a[:, 2])), "max": int(a[:, 2].max())}
    return out


def gradcam_comparison(images: list[np.ndarray], names: list[str], cfg: dict, m: LoadedModels) -> dict:
    """Informational (no pass criterion): predict()-style maps (batch 1) against the saved P5 val maps (batch 16, bf16)."""
    with np.load(repo_path(cfg["parity"]["reference"]["cam"])) as z:
        index = {n: i for i, n in enumerate(z["basenames"].tolist())}
        saved = z["layer4_low_bf16"][[index[n] for n in names]]
        target = z["class_target"][[index[n] for n in names]].tolist()
    low = np.stack([gradcam_processed(x, m.class_order.index(t), m) for x, t in zip(images, target)])
    a, b = gradcam.upsample(low), gradcam.upsample(saved)
    diff = np.abs(a - b).max(axis=(1, 2))
    dist = np.linalg.norm(gradcam.argmax_xy(a) - gradcam.argmax_xy(b), axis=1)
    return {
        "note": "information, not a gate; same target class as P5; upsampled maps in [0, 1]",
        "batch": m.batch["gradcam"],
        "n": int(len(diff)),
        "max_abs_diff": float(diff.max()),
        "median_abs_diff": float(np.median(diff)),
        "argmax_distance_px_median": float(np.median(dist)),
        "argmax_distance_px_max": float(dist.max()),
        "n_argmax_within_15px": int((dist <= 15).sum()),
    }


# ------------------------------------------------------------------ figure
def make_figure(meta: pd.DataFrame, dice: dict[str, float], cfg: dict, m: LoadedModels) -> list[str]:
    """One tumor image per class (the median-Dice one, so not hand-picked): contours and box left, Grad-CAM right."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    pc = cfg["parity"]
    picks = []
    for c in CLASS_TITLE:
        ranked = sorted((n for n in dice if meta.at[n, "class_code"] == c), key=lambda n: (dice[n], n))
        picks.append(ranked[len(ranked) // 2])
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 15), constrained_layout=True)
    for (left, right), name in zip(axes, picks):
        r = meta.loc[name]
        path = repo_path(pc["raw_dir"]) / r.rel_path
        gray, gt = load_gray(path), load_mask(repo_path(pc["raw_dir"]) / r.mask_rel_path)
        out = predict(path, device=m.device.type)
        pred = out["segmentation"]["mask"] > 0
        for ax in (left, right):
            ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax.contour(gt, levels=[0.5], colors=[GT_COLOUR], linewidths=1.6)
            ax.set_xlabel("x (pixels, original image)")
            ax.set_ylabel("y (pixels, original image)")
        if pred.any():
            left.contour(pred, levels=[0.5], colors=[PRED_COLOUR], linewidths=1.6)
            x0, y0, x1, y1 = out["segmentation"]["bbox"]
            left.add_patch(
                Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1, fill=False, ec=PRED_COLOUR, ls="--", lw=1.4)
            )
        shown = right.imshow(out["gradcam"]["map"], cmap="viridis", vmin=0, vmax=1, alpha=pc["figure_alpha"])
        fig.colorbar(shown, ax=right, shrink=0.75, label="Grad-CAM value (0-1, unitless)")
        left.set_title(
            f"{CLASS_TITLE[r.class_code]} · train_{r['index']:05d} · decision: {out['classification']['decision_name']}",
            fontsize=10,
        )
        right.set_title(
            f"Grad-CAM (layer4), model attention, target: {out['classification']['decision_name']}", fontsize=10
        )
    handles = [
        Line2D([], [], color=GT_COLOUR, lw=2, label="ground-truth mask (raw file)"),
        Line2D([], [], color=PRED_COLOUR, lw=2, label="predicted mask mapped back"),
        Line2D([], [], color=PRED_COLOUR, lw=1.5, ls="--", label="bounding box"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    fig.suptitle("Inverse mapping on dev fold-0 validation images (median-Dice tumor image of each class)", fontsize=12)
    path = repo_path(pc["figure"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=pc["fig_dpi"])
    plt.close(fig)
    return picks


# ------------------------------------------------------------------ run
def run(cfg: dict) -> dict:
    pc, ref_paths = cfg["parity"], cfg["parity"]["reference"]
    meta = val_rows(cfg)
    names = meta["basename"].tolist()
    m = load_models("cuda")  # the references were made on CUDA
    tol, dtol = pc["prob_tolerance"], pc["dice_tolerance"]

    with model_io.val_only_guard(allowed_images(meta)):
        got = per_image_pass(meta, cfg, m)
        pre = {
            "n": len(names),
            "max_abs_pixel_diff_zeroed_model_input": int(max(got["pp_diff_z"])),
            "max_abs_pixel_diff_unzeroed_crop": int(max(got["pp_diff_unzeroed"])),
            "n_geometry_equal_to_metadata": int(sum(got["geometry_ok"])),
            "n_fallback": int(meta["fallback"].sum()),
        }
        pre["pass"] = bool(
            pre["max_abs_pixel_diff_zeroed_model_input"] == 0
            and pre["max_abs_pixel_diff_unzeroed_crop"] == 0
            and pre["n_geometry_equal_to_metadata"] == len(names)
        )

        # classifier: calibrated probabilities and A15 decisions. names order = the reference's batching order
        a15 = pd.read_parquet(repo_path(ref_paths["cls_calibrated"])).set_index("image_id")
        logits = pd.read_parquet(repo_path(ref_paths["cls_logits"])).set_index("image_id")
        assert set(a15.index) == set(names) == set(logits.index), "classifier reference covers a different image set"
        cls_order = list(m.class_order)
        ref = a15.loc[names, [f"prob_{c}" for c in cls_order]].to_numpy(float)
        ref_decision = a15.loc[names, "pred_threshold"].to_numpy()
        probs = np.stack(got["probs"])
        batch = m.batch["classifier"]
        full = full_batch_count(len(names), batch)
        cls = {
            **with_decisions(prob_stats(probs[:full], ref[:full], tol), probs[:full], ref_decision[:full], m),
            "scope": f"images whose reference batch of {batch} was full",
            "reference": ref_paths["cls_calibrated"],
        }
        redo = np.stack([classify_processed(x, m, batch=len(names) - full) for x in got["processed"][full:]])
        cls["last_partial_batch"] = {
            "reference_batch": len(names) - full,
            **with_decisions(prob_stats(redo, ref[full:], tol), redo, ref_decision[full:], m),
        }
        cls["all_images_as_predict_runs"] = with_decisions(prob_stats(probs, ref, tol), probs, ref_decision, m)
        cls["max_abs_dp_reference_vs_saved_logits_over_T"] = float(
            np.abs(
                ref
                - apply_temperature(
                    logits.loc[names, [f"logit_{c}" for c in cls_order]].to_numpy(np.float32), m.temperature
                )
            ).max()
        )
        cls["pass"] = bool(cls["pass"] and cls["n_decision_agree"] == full and cls["last_partial_batch"]["pass"])
        d = np.abs(probs - ref).max(axis=1)
        cls["worst_all_images"] = [
            {
                "image_id": names[i],
                "abs_dp": float(d[i]),
                "reference_batch_full": bool(i < full),
                "p_tumor": float(1 - probs[i, m.no_idx]),
                "p_tumor_reference": float(1 - ref[i, m.no_idx]),
            }
            for i in np.argsort(d)[::-1][:5]
        ]

        # plane: images with a noisy plane label have no saved reference
        pl = pd.read_parquet(repo_path(ref_paths["plane"]))
        position = {n: i for i, n in enumerate(names)}
        pl_names = pl["image_id"].tolist()  # saved order = the reference's batching order
        pl_ref = pl[[f"prob_{c}" for c in m.plane_order]].to_numpy(float)
        pl_images = [got["processed"][position[n]] for n in pl_names]
        pl_mine = np.stack(got["plane"])[[position[n] for n in pl_names]]
        pl_batch = m.batch["plane"]
        pl_full = full_batch_count(len(pl_names), pl_batch)
        plane = {
            **prob_stats(pl_mine[:pl_full], pl_ref[:pl_full], tol),
            "scope": f"images whose reference batch of {pl_batch} was full",
            "reference": ref_paths["plane"],
            "images_without_reference": sorted(set(names) - set(pl_names)),
        }
        redo = np.stack([plane_processed(x, m, batch=len(pl_names) - pl_full) for x in pl_images[pl_full:]])
        plane["last_partial_batch"] = {
            "reference_batch": len(pl_names) - pl_full,
            **prob_stats(redo, pl_ref[pl_full:], tol),
        }
        plane["all_images_as_predict_runs"] = prob_stats(pl_mine, pl_ref, tol)
        plane["pass"] = bool(plane["pass"] and plane["last_partial_batch"]["pass"])

        # segmenter: processed space, before and after the min-area rule (every reference batch of 16 is full)
        saved = load_masks(repo_path(ref_paths["seg_masks"]))
        rehearsal = load_masks(repo_path(ref_paths["seg_masks_rehearsal"]))
        assert set(saved) == set(names), "segmentation reference covers a different image set"
        assert full_batch_count(len(names), m.batch["segmenter"]) == len(names), (
            "the segmenter reference has a partial batch"
        )
        table = pd.read_parquet(repo_path(ref_paths["seg_table"])).set_index("image_id")
        saved_post = {n: remove_small_components(saved[n], m.min_area) for n in names}

        def mask_rows(raw: list[np.ndarray], post: list[np.ndarray]) -> dict:
            return {
                "before_min_area": dice_stats(
                    np.array([dice_iou(raw[i], saved[n])[0] for i, n in enumerate(names)]), names, dtol
                ),
                "after_min_area": dice_stats(
                    np.array([dice_iou(post[i], saved_post[n])[0] for i, n in enumerate(names)]), names, dtol
                ),
            }

        seg = {
            "scope": f"all images (every reference batch of {m.batch['segmenter']} was full)",
            "reference": ref_paths["seg_masks"],
            "stored": "binary masks at sigmoid 0.5, 256x256, BEFORE min-area removal",
            "n_rehearsal_masks_differing_from_reference": int(
                sum(not np.array_equal(saved[n], rehearsal[n]) for n in names)
            ),
            "n_saved_post_area_differs_from_rehearsal_table": int(
                sum(int(saved_post[n].sum()) != int(table.at[n, "pp_pred_area"]) for n in names)
            ),
            **mask_rows(got["seg_raw"], got["seg_post"]),
        }
        seg["pass"] = bool(seg["before_min_area"]["pass"] and seg["after_min_area"]["pass"])

        end_to_end = {
            "n": len(names),
            "max_abs_dp_predict_vs_internals": float(max(got["predict_dp"])),
            "n_mask_processed_equal_to_internals": int(sum(got["predict_mask_equal"])),
            "n_predicted_tumor": int(sum(got["predict_tumor"])),
        }
        slots = slot_independence(got["processed"], cfg, m)
        latency = latency_check(meta, cfg, m)

        # diagnostics: the reference's own batching, batch 1 and the other precisions, so noise and bugs can be told apart
        print("running the diagnostic modes", flush=True)
        diagnostics = {"classifier": classifier_modes(got["processed"], ref, ref_decision, m, cfg, batch)}
        diagnostics["plane"] = {
            f"bf16_batch{pl_batch}_reference_order": prob_stats(
                apply_temperature(batched(m.plane, pl_images, m, pl_batch, m.amp).numpy(), None), pl_ref, tol
            ),
            "bf16_batch1": prob_stats(
                apply_temperature(batched(m.plane, pl_images, m, 1, m.amp).numpy(), None), pl_ref, tol
            ),
        }
        diagnostics["segmenter"] = {}
        for label, size in (
            (f"bf16_batch{m.batch['segmenter']}_reference_order", m.batch["segmenter"]),
            ("bf16_batch1", 1),
        ):
            masks = list(binarize_logits(batched(m.segmenter, got["processed"], m, size, m.amp)[:, 0]).numpy())
            diagnostics["segmenter"][label] = mask_rows(masks, [remove_small_components(x, m.min_area) for x in masks])

        cam = gradcam_comparison(got["processed"], names, cfg, m)
        mapping = inverse_mapping_pass(meta, cfg, m)
        gt_small = {n: _png(meta.at[n, "mask_path"]) > 127 for n in names if meta.at[n, "class_code"] != "no"}
        picks = make_figure(
            meta, {n: dice_iou(got["seg_post"][position[n]], g)[0] for n, g in gt_small.items()}, cfg, m
        )

    checks = {
        "preprocessing": pre["pass"],
        "classifier": cls["pass"],
        "plane": plane["pass"],
        "segmenter": seg["pass"],
        "slot_independence": slots["pass"],
        "latency": latency["pass"],
    }
    return {
        "fold": pc["fold"],
        "n_images": len(names),
        "inference_only": True,
        "device": m.device.type,
        "precision": m.precision,
        "batch_size_predict": dict(m.batch),
        "decision": "A22: evaluated-batch mode",
        "prob_tolerance": tol,
        "dice_tolerance": dtol,
        "models": m.info,
        "temperature": m.temperature,
        "threshold": m.threshold,
        "min_area": m.min_area,
        "val_only_assert": "every image is a dev fold-0 row, on neither held-out list; processed PNG reads guarded",
        "preprocessing": pre,
        "classifier": cls,
        "plane": plane,
        "segmenter": seg,
        "predict_end_to_end": end_to_end,
        "slot_independence": slots,
        "latency": latency,
        "diagnostics": diagnostics,
        "gradcam_vs_p5_val": cam,
        "inverse_mapping": mapping,
        "figure_images": picks,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/p6_inference.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    pc = cfg["parity"]
    start = time.perf_counter()
    metrics = run(cfg)
    metrics["runtime_s"] = time.perf_counter() - start
    write_metrics_json(
        repo_path(pc["metrics_json"]),
        run_id=pc["run_id"],
        phase=6,
        task="APP",
        cfg=cfg,
        metrics=metrics,
        artifacts=[pc["metrics_json"], pc["figure"]],
        split=f"dev fold-{pc['fold']} validation",
    )
    for name, ok in metrics["checks"].items():
        print(f"{name:14s} {'PASS' if ok else 'FAIL'}")
    print(f"wrote {pc['metrics_json']} and {pc['figure']} in {metrics['runtime_s']:.0f}s")
    if not metrics["all_checks_pass"]:
        print("parity not reached: stop and ask (CLAUDE.md §2)")
        sys.exit(2)


if __name__ == "__main__":
    main()
