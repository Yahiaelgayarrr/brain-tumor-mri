"""The three frozen models, loaded once and checked against what was evaluated.

Why the checks: the app must run exactly the models whose numbers are reported. Each checkpoint's sha256 is compared with the one
recorded in its validation JSON, the temperature and minimum area with the values in the decision records, and the three saved
model configs must agree on preprocessing, so one processed image can feed all of them.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import torch
import yaml

from btmri.data.transforms import build_transform
from btmri.eval import runner
from btmri.inference.preprocess import DEFAULT_CONFIG
from btmri.models.seg import build_unet
from btmri.train.data import task_spec
from btmri.train.engine import amp_dtype
from btmri.utils.metrics_io import load_config, repo_path
from btmri.xai import model_io

PREPROCESS_KEYS = ("threshold", "morph_kernel", "crop_margin", "fallback_contour_frac", "out_size", "zero_background")
N_ROTATIONS = 4
MODELS_DIR_ENV = "BTMRI_MODELS_DIR"  # where the released weights are; unset = paths.models_dir of the inference config
CPU_BATCH = {"classifier": N_ROTATIONS, "plane": 1, "segmenter": 1, "gradcam": 1}  # fp32: no padding needed


@dataclass(frozen=True)
class LoadedModels:
    """Everything inference needs. ``amp`` is the autocast dtype on CUDA and None (full precision) on CPU."""

    device: torch.device
    amp: torch.dtype | None
    classifier: torch.nn.Module
    class_order: tuple[str, ...]
    temperature: float
    threshold: float
    plane: torch.nn.Module
    plane_order: tuple[str, ...]
    segmenter: torch.nn.Module
    min_area: int
    preprocess_params: dict
    transform: Callable
    location_cfg: dict
    gradcam_layer: str
    gradcam_map_size: int
    info: dict  # per model: run_id, file, sha256
    batch: dict  # forward batch size per model call (see _batch_sizes)
    guard: dict  # D-020/A21: threshold, uncertainty, min_short_side
    lock: threading.Lock = field(default_factory=threading.Lock)  # Grad-CAM hooks live on the shared classifier

    @property
    def precision(self) -> str:
        return "fp32" if self.amp is None else {torch.bfloat16: "bf16", torch.float16: "fp16"}[self.amp]

    @property
    def no_idx(self) -> int:
        return self.class_order.index("no")


def resolve_device(device: str | None, config_path: str | Path = DEFAULT_CONFIG) -> str:
    """ "auto"/None -> config default -> "cuda" if available else "cpu"."""
    name = device or load_config(repo_path(config_path))["device"]
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if name not in ("cuda", "cpu"):
        raise ValueError(f"device must be auto, cuda or cpu, got {name!r}")
    return name


def _check_sha(name: str, sha: str, reference: str) -> None:
    expected = json.loads(repo_path(reference).read_text())["metrics"]["checkpoint_sha256"]
    if sha != expected:
        raise RuntimeError(
            f"{name}: checkpoint sha256 {sha[:12]}... differs from the evaluated one {expected[:12]}... ({reference})"
        )


def _batch_sizes(cfg: dict, device: torch.device, model_cfgs: dict) -> dict:
    """Batch size of every forward pass.

    Why a single uploaded image is run as a whole batch on CUDA (A22): in bf16, cuDNN chooses its convolution kernel from the batch
    shape, so the same pixels give slightly different probabilities and masks at batch 1 than in the batched evaluation. Filling the
    reference batch reproduces the evaluated arithmetic; only one slot (or the four rotation slots) is read. On CPU, fp32 does not
    depend on the batch size, so nothing is padded.
    """
    if device.type != "cuda":
        return dict(CPU_BATCH)
    sizes = {k: int(v) for k, v in cfg["inference"]["reference_batch"].items()}
    for name, model_cfg in model_cfgs.items():
        if sizes[name] != int(model_cfg["train"]["batch_size"]):
            raise RuntimeError(f"{name}: reference_batch {sizes[name]} is not the batch size of its validation run")
    if sizes["classifier"] < N_ROTATIONS:
        raise RuntimeError("the classifier batch must hold the four rotations")
    return sizes


def _entry(models_dir: Path, spec: dict, sha: str) -> dict:
    path = models_dir / spec["run_id"] / spec["weights"]
    root = repo_path("")
    return {
        "run_id": spec["run_id"],
        "file": str(path.relative_to(root)) if path.is_relative_to(root) else path.name,
        "sha256": sha,
    }


def _shared_settings(cfg: dict) -> tuple:
    """What must be identical for one processed image to be valid input for a model."""
    data = cfg["data"]
    return ({k: cfg["standardize"][k] for k in PREPROCESS_KEYS}, data["image_variant"], data["imagenet"])


@lru_cache(maxsize=None)
def _load(device_name: str, config_path: str, models_dir_override: str) -> LoadedModels:
    cfg = load_config(repo_path(config_path))
    models_dir = repo_path(models_dir_override or cfg["paths"]["models_dir"])  # override: CLI / CI (P8a.4)
    device = torch.device(device_name)
    cls, pln, seg = cfg["classifier"], cfg["plane"], cfg["segmenter"]

    # classifier: the P3/P5 loader (config, calibration.json, threshold.json, same seed and flags)
    clf = model_io.load_classifier(cls["run_id"], models_dir, device)
    _check_sha("classifier", clf.checkpoint_sha256, cls["sha_reference"])
    if round(clf.temperature, 3) != cls["expected_temperature"]:
        raise RuntimeError(f"temperature {clf.temperature} is not the evaluated {cls['expected_temperature']}")

    plane_cfg = yaml.safe_load((models_dir / pln["run_id"] / "config.yaml").read_text())
    plane_spec = task_spec(plane_cfg)
    plane_model, plane_sha = runner._load_model(models_dir / pln["run_id"], plane_cfg, len(plane_spec.order), device)
    _check_sha("plane", plane_sha, pln["sha_reference"])

    seg_dir = models_dir / seg["run_id"]
    seg_cfg = yaml.safe_load((seg_dir / "config.yaml").read_text())
    unet = build_unet(seg_cfg["model"], pretrained=False)
    unet.load_state_dict(torch.load(seg_dir / seg["weights"], map_location="cpu", weights_only=True)["state_dict"])
    unet = unet.to(device).eval()
    seg_sha = hashlib.sha256((seg_dir / seg["weights"]).read_bytes()).hexdigest()
    _check_sha("segmenter", seg_sha, seg["sha_reference"])
    min_area = int(json.loads((seg_dir / "postprocess.json").read_text())["min_area"])
    if min_area != seg["expected_min_area"]:
        raise RuntimeError(f"min_area {min_area} is not the pre-registered {seg['expected_min_area']}")
    if float(seg_cfg["eval"]["threshold"]) != 0.5:
        raise RuntimeError("the segmenter's sigmoid threshold must be 0.5 (D-012)")

    reference = _shared_settings(clf.cfg)
    for name, other in (("plane", plane_cfg), ("segmenter", seg_cfg)):
        if _shared_settings(other) != reference:
            raise RuntimeError(f"{name} was trained with different preprocessing or normalization than the classifier")
    if clf.cfg["data"]["image_variant"] != "zeroed" or clf.cfg["standardize"]["zero_background"]["dilation_px"] != 10:
        raise RuntimeError("expected zeroed images with dilation 10 px (D-004 A9/A12)")

    return LoadedModels(
        device=device,
        amp=amp_dtype() if device.type == "cuda" else None,
        classifier=clf.model,
        class_order=tuple(clf.order),
        temperature=clf.temperature,
        threshold=float(cls["decision_threshold"]),
        plane=plane_model,
        plane_order=tuple(plane_spec.order),
        segmenter=unet,
        min_area=min_area,
        preprocess_params=clf.cfg["standardize"],
        transform=build_transform(clf.cfg, train=False),
        location_cfg=load_config(repo_path(cfg["paths"]["location_config"])),
        gradcam_layer=cfg["gradcam"]["layer"],
        gradcam_map_size=int(cfg["gradcam"]["map_size"]),
        info={
            "classifier": _entry(models_dir, cls, clf.checkpoint_sha256),
            "plane": _entry(models_dir, pln, plane_sha),
            "segmenter": _entry(models_dir, seg, seg_sha),
        },
        batch=_batch_sizes(cfg, device, {"classifier": clf.cfg, "plane": plane_cfg, "segmenter": seg_cfg}),
        guard=dict(cfg["guard"]),
    )


def load_models(device: str | None = None, config_path: str | Path = DEFAULT_CONFIG) -> LoadedModels:
    """The frozen models on ``device``; the same object on every later call (``functools.lru_cache``)."""
    return _load(resolve_device(device, config_path), str(config_path), os.environ.get(MODELS_DIR_ENV, ""))
