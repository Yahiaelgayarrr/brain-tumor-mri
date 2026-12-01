"""Grad-CAM maps of the frozen classifier, computed by the installed pytorch-grad-cam (D-016; Phase 5 brief step 5).

Grad-CAM in one sentence: weight each feature map of a convolutional layer by how strongly it pushes the chosen class score (the mean
gradient), add them up, and keep the positive part; the result is a coarse "where did this class evidence come from" map.

The library is used as installed. We only (1) keep the low-resolution weighted sum it computes before its own ReLU, and (2) cast the
captured activations and gradients to float32, because numpy has no bfloat16.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import scale_cam_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr
from torch import nn

MAP_SIZE = 256


def to_float32(tensor: torch.Tensor) -> torch.Tensor:
    """The library's ``reshape_transform`` hook: no reshape, only the dtype (a no-op in full precision)."""
    return tensor.float()


class CaptureGradCAM(GradCAM):
    """GradCAM that also keeps ``low``: the weighted activation sum (N, h, w) before ReLU, exactly as the library computed it."""

    def get_cam_image(self, *args, **kwargs) -> np.ndarray:
        cam = super().get_cam_image(*args, **kwargs)
        self.low = np.array(cam, dtype=np.float32)
        return cam


def target_layer(model: nn.Module, name: str) -> nn.Module:
    """Last block of a ResNet stage (``layer4`` -> ``model.layer4[-1]``)."""
    return getattr(model, name)[-1]


@dataclass
class CamBatch:
    low: np.ndarray  # (N, h, w) float32, before ReLU
    library: np.ndarray  # (N, size, size) float32, the library's own output
    logits: np.ndarray  # (N, classes) float32, of the same forward pass the gradients came from


def compute_cams(
    model: nn.Module,
    x: torch.Tensor,
    targets: list[int],
    layer: nn.Module,
    map_size: int,
    autocast_dtype: torch.dtype | None = None,
) -> CamBatch:
    """One forward and backward pass of one batch for one layer.

    ``targets`` are the class indices explained (one per image). ``autocast_dtype`` None = full precision. The map size is asserted
    because the pointing-game resolution claims (8x8, 16x16) depend on it.
    """
    cam = CaptureGradCAM(model=model, target_layers=[layer], reshape_transform=to_float32)
    # not a ``with cam:`` block: the library's __exit__ swallows IndexError, which would hide a real failure
    try:
        device_type = next(model.parameters()).device.type
        with torch.autocast(device_type, dtype=autocast_dtype or torch.bfloat16, enabled=autocast_dtype is not None):
            library = cam(x, [ClassifierOutputTarget(int(t)) for t in targets])
        low, logits = cam.low, cam.outputs.detach().float().cpu().numpy()
    finally:
        cam.activations_and_grads.release()
        model.zero_grad(set_to_none=True)
    if low.shape != (len(targets), map_size, map_size):
        raise AssertionError(f"low-resolution map {low.shape}, expected ({len(targets)}, {map_size}, {map_size})")
    return CamBatch(low, np.asarray(library, dtype=np.float32), logits)


def upsample(low: np.ndarray, size: int = MAP_SIZE) -> np.ndarray:
    """(N, h, w) pre-ReLU maps -> (N, size, size) maps in [0, 1], equal to the library output (answer A1).

    ``scale_cam_image(scale_cam_image(max(low, 0), (size, size)))``: the library min-max scales and resizes each layer, then min-max
    scales once more. Why this is simply "bilinear resize, then per-image min-max to [0, 1]": bilinear resize is affine-equivariant
    (every output pixel is a weighted mean whose weights sum to 1, so resize(a*m + b) = a*resize(m) + b), the first min-max is such an
    affine map, and the final min-max removes any affine map. (The library's 1e-7 in the denominator makes the two agree to about that
    order, not bit for bit.) An all-zero positive part stays all zero.
    """
    return scale_cam_image(scale_cam_image(np.maximum(low, 0), (size, size)))


def is_all_zero(low: np.ndarray) -> np.ndarray:
    """Per image: no positive evidence at all, so the map has no maximum worth pointing at."""
    return ~(low > 0).any(axis=(1, 2))


def argmax_xy(up: np.ndarray) -> np.ndarray:
    """(N, 2) pixel coordinates (x, y) of each map's maximum; ties take the first in row-major order."""
    y, x = np.divmod(up.reshape(len(up), -1).argmax(1), up.shape[2])
    return np.stack([x, y], axis=1)


def spearman_positive(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of the positive parts of two low-resolution maps; NaN if either positive part is constant."""
    p, q = np.maximum(a, 0).ravel(), np.maximum(b, 0).ravel()
    if np.ptp(p) == 0 or np.ptp(q) == 0:
        return float("nan")
    return float(spearmanr(p, q).statistic)


def equivalence(low_a: np.ndarray, low_b: np.ndarray, tolerance_px: float, size: int = MAP_SIZE) -> dict:
    """Per-image agreement of two precision variants of the same maps (answer A2).

    * Spearman of the positive low-res maps; images where it is undefined (a constant map) are counted and left out of the median.
    * Upsampled argmax points within ``tolerance_px`` (Euclidean). Two all-zero maps agree; exactly one all-zero map does not.
    """
    rho = np.array([spearman_positive(a, b) for a, b in zip(low_a, low_b)])
    zero_a, zero_b = is_all_zero(low_a), is_all_zero(low_b)
    dist = np.linalg.norm(argmax_xy(upsample(low_a, size)) - argmax_xy(upsample(low_b, size)), axis=1)
    within = np.where(zero_a | zero_b, zero_a & zero_b, dist <= tolerance_px)
    defined = rho[~np.isnan(rho)]
    q = (lambda v: float(np.quantile(defined, v))) if len(defined) else (lambda v: float("nan"))
    return {
        "n": int(len(rho)),
        "n_spearman_undefined": int(np.isnan(rho).sum()),
        "median_spearman": q(0.5),
        "q05_spearman": q(0.05),
        "min_spearman": q(0.0),
        "tolerance_px": float(tolerance_px),
        "n_argmax_within": int(within.sum()),
        "share_argmax_within": float(within.mean()),
        "n_all_zero_either": int((zero_a | zero_b).sum()),
        "n_all_zero_both": int((zero_a & zero_b).sum()),
    }


def disagreement_profile(
    low_a: np.ndarray, low_b: np.ndarray, groups: np.ndarray, tolerance_px: float, size: int = MAP_SIZE
) -> dict:
    """Descriptive only (added after the rule outcome was seen; no ground truth, changes nothing): where do the argmax points differ?

    * distance quantiles and the share within several radii (32 px = one cell of the 8x8 map);
    * the same agreement numbers per group of images;
    * ``a_value_at_b_argmax``: among images farther apart than the tolerance, map A's value (0..1) where map B has its maximum. Near 1
      means two almost equal peaks swapped places; near 0 means the two maps really disagree.
    """
    up_a, up_b = upsample(low_a, size), upsample(low_b, size)
    at_a, at_b = argmax_xy(up_a), argmax_xy(up_b)
    dist = np.linalg.norm(at_a - at_b, axis=1)
    far = (dist > tolerance_px) & ~is_all_zero(low_a) & ~is_all_zero(low_b)
    value = up_a[np.flatnonzero(far), at_b[far, 1], at_b[far, 0]]

    def q(v, levels):
        return {f"q{int(p * 100):02d}": float(np.quantile(v, p)) for p in levels} if len(v) else {}

    return {
        "distance_px": q(dist, (0.5, 0.75, 0.9, 0.95, 0.99)),
        "share_within_px": {str(r): float((dist <= r).mean()) for r in (0, int(tolerance_px), 32, 64)},
        "per_group": {
            str(g): equivalence(low_a[groups == g], low_b[groups == g], tolerance_px, size) for g in np.unique(groups)
        },
        "n_farther_than_tolerance": int(far.sum()),
        "a_value_at_b_argmax": q(value, (0.1, 0.5, 0.9)),
    }


def equivalence_rule(stats: dict, min_median_spearman: float, min_share_within: float) -> dict:
    """The pre-registered decision: both conditions -> the test run uses fp32 only; otherwise stop and ask."""
    ok = bool(stats["median_spearman"] >= min_median_spearman and stats["share_argmax_within"] >= min_share_within)
    return {
        "min_median_spearman": min_median_spearman,
        "min_share_argmax_within": min_share_within,
        "median_spearman": stats["median_spearman"],
        "share_argmax_within": stats["share_argmax_within"],
        "passed": ok,
        "outcome": "test run uses fp32 only" if ok else "STOP and ask",
    }
