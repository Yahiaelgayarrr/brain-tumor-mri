"""Albumentations pipelines (D-010). Train: geometry + intensity augmentation; val/test: normalize only (L6).

Why a module of its own: the SAME transform object receives ``image=..., mask=...`` so rotation/scale/flip hit image and mask
identically (a mask that drifts from its image would silently teach the segmenter the wrong tumor). Masks use nearest-neighbour
interpolation so they stay binary. There is NO vertical flip: anatomy has a fixed up/down (D-010), only left/right is symmetric.
Extra ops (Downscale of D-010 A12, blur ...) come from ``data.augmentation.extra`` in the config, so adding one needs no code change.
"""
from __future__ import annotations

import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

EXTRA_OPS = {"Downscale": A.Downscale, "GaussianBlur": A.GaussianBlur}  # allow-list: config names -> albumentations classes


def _extra(spec: dict) -> A.BasicTransform:
    """Build one config-declared extra op, e.g. ``{name: Downscale, scale_range: [0.5, 1.0], p: 0.4}``."""
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in spec.items() if k != "name"}
    if spec["name"] not in EXTRA_OPS:
        raise ValueError(f"unsupported extra augmentation {spec['name']!r}; allowed: {sorted(EXTRA_OPS)}")
    if spec["name"] == "GaussianBlur":
        kw.setdefault("blur_limit", 0)  # 0 = derive the kernel from sigma
    return EXTRA_OPS[spec["name"]](**kw)


def normalize_op(cfg: dict) -> A.Normalize:
    """ImageNet mean/std on a uint8 image (scaled by 255 inside the op)."""
    return A.Normalize(mean=tuple(cfg["data"]["imagenet"]["mean"]), std=tuple(cfg["data"]["imagenet"]["std"]), max_pixel_value=255.0)


def build_transform(cfg: dict, train: bool) -> A.Compose:
    """Train: HFlip, Affine(rotate, scale; constant border 0; mask nearest), BrightnessContrast, [extra], Normalize, ToTensorV2.
    Val/test: Normalize + ToTensorV2 (no random op)."""
    if not train:
        return A.Compose([normalize_op(cfg), ToTensorV2()])
    a = cfg["data"]["augmentation"]
    ops: list[A.BasicTransform] = [
        A.HorizontalFlip(p=a["hflip_p"]),
        A.Affine(rotate=tuple(a["affine"]["rotate"]), scale=tuple(a["affine"]["scale"]), border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0,
                 interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST, p=a["affine"]["p"]),
        A.RandomBrightnessContrast(brightness_limit=a["brightness_contrast"]["brightness"], contrast_limit=a["brightness_contrast"]["contrast"],
                                   p=a["brightness_contrast"]["p"]),
    ]
    ops += [_extra(s) for s in a.get("extra", [])]
    return A.Compose(ops + [normalize_op(cfg), ToTensorV2()])
