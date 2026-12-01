"""``predict()``: one uploaded slice -> detection, type, plane, mask, location text and Grad-CAM (output schema: docs/APP.md).

Why one function: the app, the tests and the parity run must all go through the same code, so that what is demonstrated is what
was evaluated. Inference only: nothing is trained, tuned or re-calibrated here.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from btmri.data.datasets import gray_to_3ch
from btmri.eval.calibration import apply_temperature
from btmri.eval.metrics import decide_threshold
from btmri.eval.seg_metrics import remove_small_components
from btmri.eval.seg_predict import THRESHOLD as SIGMOID_THRESHOLD
from btmri.eval.seg_predict import binarize_logits
from btmri.inference.guards import evaluate_guards, input_warnings, rotation_inputs
from btmri.inference.mapping import bbox_of, heatmap_to_original, mask_to_original
from btmri.inference.models import N_ROTATIONS, LoadedModels, load_models
from btmri.inference.preprocess import DEFAULT_CONFIG, ImageInput, InputError, Processed, load_upload, preprocess_gray
from btmri.location.brain import brain_mask_from_processed
from btmri.location.describe import PLANES, describe_location, location_sentence
from btmri.utils.metrics_io import load_config, repo_path
from btmri.xai import gradcam

SCHEMA_VERSION = "1.0"
DISCLAIMER = (
    "Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions."  # D-020 item 5
)
NO_TUMOR_SENTENCE = "No tumor region found."
NO_BRAIN_SENTENCE = "Location unavailable: no brain region was found."
CLASS_NAMES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}
PLANE_CODES = {"axial": "ax", "coronal": "co", "sagittal": "sa"}
MASK_VALUE = 255
CPU_NOTE_TEMPLATE = (
    "Reported results were computed on GPU (bf16). On CPU, borderline images can get a different answer "
    "({n_diff} of {n} validation decisions differed; see p6_parity.json)."
)  # A22


# ------------------------------------------------------------------ model calls on a processed image
def _tensor(x: np.ndarray, m: LoadedModels) -> torch.Tensor:
    """Processed uint8 256x256 -> 1x3x256x256, with the evaluation transform (channel replicate, ImageNet mean/std)."""
    if x.dtype != np.uint8 or x.shape != (256, 256):
        raise ValueError(f"expected a processed uint8 256x256 image, got {x.dtype} {x.shape}")
    return m.transform(image=gray_to_3ch(x))["image"].unsqueeze(0).to(m.device)


def rotations(x: np.ndarray) -> list[np.ndarray]:
    """The processed image rotated 0, 90, 180 and 270 degrees clockwise (``np.rot90(k=-i)``, as P5's rot90cw / rot180 / rot90ccw)."""
    return [np.ascontiguousarray(np.rot90(x, k=-i)) for i in range(N_ROTATIONS)]


def _batch(images: list[np.ndarray], size: int, m: LoadedModels) -> torch.Tensor:
    """``images`` in the first slots, copies of ``images[0]`` in the rest, ``size`` slots in all (see models._batch_sizes)."""
    if size < len(images):
        raise ValueError(f"batch size {size} cannot hold {len(images)} images")
    tensor = torch.cat([_tensor(x, m) for x in images])
    return torch.cat([tensor, tensor[:1].repeat(size - len(images), 1, 1, 1)]) if size > len(images) else tensor


def _forward(model: torch.nn.Module, images: list[np.ndarray], size: int, m: LoadedModels) -> torch.Tensor:
    """Eval-mode forward pass of the padded batch under the evaluation precision; float32 output of ALL slots on the CPU."""
    tensor = _batch(images, size, m)
    context = nullcontext() if m.amp is None else torch.autocast(m.device.type, dtype=m.amp)
    with m.lock, torch.no_grad():
        model.eval()
        with context:
            out = model(tensor)
    return out.float().cpu()


def classify_rotations(x: np.ndarray, models: LoadedModels | None = None, batch: int | None = None) -> np.ndarray:
    """Calibrated probabilities (4 rotations, 4 classes) of one processed image: row 0 is the upright image, rows 1-3 are
    90, 180 and 270 degrees clockwise, all from one forward pass. ``batch`` overrides the batch size (parity diagnostics only)."""
    m = models or load_models()
    logits = _forward(m.classifier, rotations(x), batch or m.batch["classifier"], m)[:N_ROTATIONS]
    return apply_temperature(logits.numpy(), m.temperature)


def classify_processed(x: np.ndarray, models: LoadedModels | None = None, batch: int | None = None) -> np.ndarray:
    """Calibrated probabilities (4,) in the order ``models.class_order`` (gl, me, pi, no) for one processed image."""
    return classify_rotations(x, models, batch)[0]


def plane_processed(x: np.ndarray, models: LoadedModels | None = None, batch: int | None = None) -> np.ndarray:
    """Plane probabilities (3,) in the order ``models.plane_order``; the plane model is not temperature-scaled."""
    m = models or load_models()
    return apply_temperature(_forward(m.plane, [x], batch or m.batch["plane"], m)[:1].numpy(), None)[0]


@dataclass(frozen=True)
class SegResult:
    raw: np.ndarray  # bool 256x256, sigmoid > 0.5
    mask: np.ndarray  # bool 256x256, components smaller than min_area removed


def segment_processed(x: np.ndarray, models: LoadedModels | None = None, batch: int | None = None) -> SegResult:
    """U-Net mask of one processed image, before and after the min-area rule."""
    m = models or load_models()
    raw = binarize_logits(_forward(m.segmenter, [x], batch or m.batch["segmenter"], m)[:1, 0])[0].numpy()
    return SegResult(raw, remove_small_components(raw, m.min_area))


def gradcam_processed(x: np.ndarray, target: int, models: LoadedModels | None = None) -> np.ndarray:
    """Pre-ReLU layer4 Grad-CAM (8x8) of class index ``target``, computed as in P5 (bf16 on CUDA at P5-XAI-002's batch size,
    fp32 on CPU). Each slot's gradient depends only on its own image (eval-mode batch norm), so the copies change no gradient."""
    m = models or load_models()
    tensor = _batch([x], m.batch["gradcam"], m)
    with m.lock:
        m.classifier.eval()
        out = gradcam.compute_cams(
            m.classifier,
            tensor,
            [int(target)] * len(tensor),
            gradcam.target_layer(m.classifier, m.gradcam_layer),
            m.gradcam_map_size,
            m.amp,
        )
    return out.low[0]


def cpu_parity_counts(config_path: str | Path = DEFAULT_CONFIG) -> dict:
    """A22: {n_diff, n, source} = validation decisions that differ on CPU fp32, read from the parity JSON (never typed by hand)."""
    path = repo_path(load_config(repo_path(config_path))["inference"]["parity_json"])
    row = json.loads(path.read_text())["metrics"]["diagnostics"]["classifier"]["cpu_fp32_batch1"]
    root = repo_path("")
    source = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    return {"n_diff": row["n"] - row["n_decision_agree"], "n": row["n"], "source": source}


def cpu_numerics_note(config_path: str | Path = DEFAULT_CONFIG) -> dict:
    """A22: on CPU, say that the answer can differ, with the counts read from the parity run (never typed by hand)."""
    counts = cpu_parity_counts(config_path)
    return {
        "code": "cpu_numerics",
        "severity": "note",
        "message": CPU_NOTE_TEMPLATE.format(n_diff=counts["n_diff"], n=counts["n"]),
    }


# ------------------------------------------------------------------ output blocks
def _plane_code(plane: str) -> str:
    """Accept "ax"/"co"/"sa" or "axial"/"coronal"/"sagittal"."""
    if plane not in PLANES:
        raise InputError(f"plane_override must be one of {sorted(PLANES)}, got {plane!r}")
    return PLANE_CODES[PLANES[plane]]


def _classification(probs: np.ndarray, m: LoadedModels) -> tuple[dict, dict, int]:
    """A15: tumor if P(tumor) = 1 - P(no) >= threshold, then type = argmax over the three tumor classes."""
    decision = int(decide_threshold(probs[None], m.threshold, m.no_idx)[0])
    tumor = decision != m.no_idx
    code = m.class_order[decision]
    detection = {
        "tumor": tumor,
        "decision": "tumor" if tumor else "no_tumor",
        "p_tumor": float(1.0 - probs[m.no_idx]),
        "threshold": m.threshold,
        "rule": "A15: tumor if calibrated P(tumor) >= threshold",
    }
    classification = {
        "probabilities": {c: float(p) for c, p in zip(m.class_order, probs)},
        "temperature": float(m.temperature),
        "argmax": m.class_order[int(probs.argmax())],
        "decision": code,
        "decision_name": CLASS_NAMES[code],
        "type": code if tumor else None,
        "type_name": CLASS_NAMES[code] if tumor else None,
        "type_probability": float(probs[decision]) if tumor else None,
    }
    return detection, classification, decision


def _segmentation(result: SegResult | None, processed: Processed, m: LoadedModels) -> dict:
    """Mask in both frames. When the classifier says "no tumor" the segmenter is not run and both masks are zero."""
    small = np.zeros((256, 256), bool) if result is None else result.mask
    full = mask_to_original(small, processed)
    return {
        "ran": result is not None,
        "mask": full.astype(np.uint8) * MASK_VALUE,
        "mask_processed": small.astype(np.uint8) * MASK_VALUE,
        "bbox": bbox_of(full),
        "area_px": int(full.sum()),
        "area_px_processed": int(small.sum()),
        "sigmoid_threshold": SIGMOID_THRESHOLD,
        "min_area": m.min_area,
    }


def _location(
    result: SegResult | None, processed: Processed, mask_original: np.ndarray, plane: str, m: LoadedModels
) -> dict:
    """Location facts are computed in the processed frame (as in P5); the centroid of the mapped mask is also given."""
    out = {
        "available": False,
        "sentence": NO_TUMOR_SENTENCE,
        "plane": PLANES[plane],
        "frame": "processed_256",
        "facts": None,
        "centroid_original": None,
    }
    if result is None or not result.mask.any():
        return out
    if not processed.processed.any():
        return {**out, "sentence": NO_BRAIN_SENTENCE}
    facts = describe_location(result.mask, brain_mask_from_processed(processed.processed), plane, m.location_cfg)
    ys, xs = np.nonzero(mask_original)  # from the mask that is drawn, so the point and the overlay agree
    return {
        **out,
        "available": True,
        "sentence": location_sentence(facts),
        "facts": facts,
        "centroid_original": [float(xs.mean()), float(ys.mean())] if len(xs) else None,
    }


def _gradcam(low: np.ndarray, processed: Processed, target: int, m: LoadedModels) -> dict:
    heat = gradcam.upsample(low[None])[0]
    return {
        "map": heatmap_to_original(heat, processed),
        "target_class": m.class_order[target],
        "target_rule": "the A15 decision (tumor type, or 'no'), as in P5",
        "layer": m.gradcam_layer,
        "map_size": m.gradcam_map_size,
        "precision": m.precision,
        "all_zero": bool(gradcam.is_all_zero(low[None])[0]),
    }


@contextmanager
def _timed(store: dict, name: str) -> Iterator[None]:
    start = time.perf_counter()
    yield
    store[name] = (time.perf_counter() - start) * 1000.0


# ------------------------------------------------------------------ the entry point
def predict(
    image: ImageInput,
    rotate: int = 0,
    plane_override: str | None = None,
    *,
    device: str | None = None,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict:
    """Run the whole pipeline on one image (see :func:`_run`; the result is the documented output of docs/APP.md)."""
    return _run(image, rotate, plane_override, device, config_path)[0]


def predict_with_details(
    image: ImageInput,
    rotate: int = 0,
    plane_override: str | None = None,
    *,
    device: str | None = None,
    config_path: str | Path = DEFAULT_CONFIG,
) -> tuple[dict, dict]:
    """:func:`predict` plus the intermediate values the command line reports (P8a.4): ``details`` holds ``rotation_probs``
    (4 rotations x 4 classes, calibrated), ``guard_inputs`` (the arguments of the rotation guard) and the ``guard`` settings.
    Same code path as ``predict``: this is the one function that does the work."""
    return _run(image, rotate, plane_override, device, config_path)


def _run(
    image: ImageInput, rotate: int, plane_override: str | None, device: str | None, config_path: str | Path
) -> tuple[dict, dict]:
    """Run the whole pipeline on one image.

    ``rotate`` (0/90/180/270, clockwise) is applied before preprocessing, and every coordinate in the result refers to the rotated
    original. ``plane_override`` replaces the predicted plane in the location text; both are reported. Raises :class:`InputError`
    for an unusable upload, before any model is loaded. ``latency_ms`` excludes the one-time model loading.
    ``config_path`` names another inference config, e.g. one whose ``paths.models_dir`` is a freshly downloaded folder.
    """
    override = None if plane_override is None else _plane_code(plane_override)
    latency: dict[str, float] = {}
    with _timed(latency, "decode"):
        upload = load_upload(image, rotate)
    m = load_models(device, config_path)
    if m.guard["threshold"] is None:
        raise RuntimeError("guard.threshold is not set in the config: run btmri.inference.guard_sweep")
    with _timed(latency, "preprocessing"):
        processed = preprocess_gray(upload, m.preprocess_params)
    with _timed(latency, "classification"):
        rotation_probs = classify_rotations(processed.processed, m)
        probs = rotation_probs[0]
        detection, classification, decision = _classification(probs, m)
    with _timed(latency, "plane"):
        plane_probs = plane_processed(processed.processed, m)
        predicted = m.plane_order[int(plane_probs.argmax())]
    used = override or predicted
    warnings = input_warnings(processed.original_shape, processed.fallback, m.guard["min_short_side"])
    guard_inputs = rotation_inputs(rotation_probs, m.class_order, m.threshold)
    guard_warnings, notes = evaluate_guards(
        **guard_inputs,
        t=m.guard["threshold"],
        uncertainty=m.guard["uncertainty"],
    )
    if m.device.type == "cpu":
        notes.append(cpu_numerics_note(config_path))
    with _timed(latency, "segmentation"):
        result = segment_processed(processed.processed, m) if detection["tumor"] else None
        segmentation = _segmentation(result, processed, m)
    with _timed(latency, "location"):
        location = _location(result, processed, segmentation["mask"], used, m)
    with _timed(latency, "gradcam"):
        cam = _gradcam(gradcam_processed(processed.processed, decision, m), processed, decision, m)
    latency["total"] = sum(latency.values())
    details = {"rotation_probs": rotation_probs, "guard_inputs": guard_inputs, "guard": dict(m.guard)}
    result = {
        "schema_version": SCHEMA_VERSION,
        "input": {
            "source_type": upload.source_type,
            "format": upload.format,
            "mode": upload.mode,
            "uploaded_shape": list(upload.uploaded_shape),
            "original_shape": list(processed.original_shape),
            "rotate": upload.rotate,
        },
        "preprocessing": {
            "crop_box": list(processed.crop_box),
            "pad": dict(processed.pad),
            "square_side": processed.square_side,
            "scale": processed.scale,
            "interp": processed.interp,
            "out_size": int(m.preprocess_params["out_size"]),
            "fallback": processed.fallback,
            "fallback_reason": processed.fallback_reason,
            "contour_area_frac": processed.contour_area_frac,
        },
        "detection": detection,
        "classification": classification,
        "plane": {
            "predicted": predicted,
            "probabilities": {c: float(p) for c, p in zip(m.plane_order, plane_probs)},
            "override": override,
            "used": used,
        },
        "segmentation": segmentation,
        "location": location,
        "gradcam": cam,
        "warnings": warnings + guard_warnings,
        "notes": notes,
        "models": {k: dict(v) for k, v in m.info.items()},
        "latency_ms": latency,
        "device": {"type": m.device.type, "precision": m.precision, "batch": dict(m.batch)},
        "disclaimer": DISCLAIMER,
    }
    return result, details
