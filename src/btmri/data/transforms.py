"""Albumentations pipelines (D-010, D-010 A12) and the processed-space resolution perturbation helper.

Train pipeline, in this order (all random ops train-only, L6):

1. **geometric** (image + mask together): HorizontalFlip, Affine (rotate, scale; constant border 0; mask nearest). No vertical flip.
2. ``zero_mask = (image == 0)`` is recorded. After the geometric step the image still has the exact black background of the zeroed
   crops (D-004 A9), and a mask that must stay aligned.
3. **photometric** (image only): Downscale (resolution randomization, D-010 A12), RandomBrightnessContrast.
4. ``image[zero_mask] = 0``: the photometric ops are NOT allowed to lift the black background to grey or blur tumor-free background
   into the head edge. A uniform grey background would be a source cue of its own; keeping it exactly 0 keeps the A9 zeroing meaningful.
5. Normalize (ImageNet) + ToTensorV2.

Why a wrapper instead of one ``A.Compose``: the photometric ops must not touch the mask, and step 4 needs the zero pattern from before
step 3. Val/test: Normalize + ToTensorV2 only, no random op, no Downscale.
"""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

EXTRA_OPS = {
    "Downscale": A.Downscale,
    "GaussianBlur": A.GaussianBlur,
}  # allow-list for config-declared photometric extras


def _extra(spec: dict) -> A.BasicTransform:
    """Build one config-declared extra photometric op, e.g. ``{name: GaussianBlur, sigma_limit: [0.3, 0.7], p: 0.5}``."""
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in spec.items() if k != "name"}
    if spec["name"] not in EXTRA_OPS:
        raise ValueError(f"unsupported extra augmentation {spec['name']!r}; allowed: {sorted(EXTRA_OPS)}")
    if spec["name"] == "GaussianBlur":
        kw.setdefault("blur_limit", 0)  # 0 = derive the kernel from sigma
    return EXTRA_OPS[spec["name"]](**kw)


def normalize_op(cfg: dict) -> A.Normalize:
    """ImageNet mean/std on a uint8 image (scaled by 255 inside the op)."""
    return A.Normalize(
        mean=tuple(cfg["data"]["imagenet"]["mean"]), std=tuple(cfg["data"]["imagenet"]["std"]), max_pixel_value=255.0
    )


def downscale_op(d: dict) -> A.Downscale:
    """Resolution-randomizing op: shrink by a random factor in [scale_min, scale_max] with INTER_AREA, enlarge back with INTER_LINEAR."""
    return A.Downscale(
        scale_range=(d["scale_min"], d["scale_max"]),
        interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR},
        p=d["p"],
    )


class TrainTransform:
    """Train transform with zero-preserving photometric augmentation. Call as ``t(image=img[, mask=m])`` -> dict(image, [mask])."""

    def __init__(self, cfg: dict):
        a = cfg["data"]["augmentation"]
        self.geometric = A.Compose(
            [
                A.HorizontalFlip(p=a["hflip_p"]),
                A.Affine(
                    rotate=tuple(a["affine"]["rotate"]),
                    scale=tuple(a["affine"]["scale"]),
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=a["affine"]["p"],
                ),
            ]
        )
        photo: list[A.BasicTransform] = []
        d = cfg["data"].get("augment", {}).get("downscale")
        if d:
            photo.append(downscale_op(d))
        photo.append(
            A.RandomBrightnessContrast(
                brightness_limit=a["brightness_contrast"]["brightness"],
                contrast_limit=a["brightness_contrast"]["contrast"],
                p=a["brightness_contrast"]["p"],
            )
        )
        photo += [_extra(s) for s in a.get("extra", [])]
        self.photometric = A.Compose(photo)
        self.finish = A.Compose([normalize_op(cfg), ToTensorV2()])

    @property
    def transforms(self) -> list[A.BasicTransform]:
        """Flat list of all ops in application order (for inspection and tests)."""
        return [*self.geometric.transforms, *self.photometric.transforms, *self.finish.transforms]

    def set_random_seed(self, seed: int) -> None:
        """Seed the two random stages (different offsets so they are not correlated)."""
        self.geometric.set_random_seed(seed)
        self.photometric.set_random_seed(seed + 1)

    def augment(
        self, image: np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Steps 1-4 (everything before Normalize). Returns (uint8 image, mask or None, zero_mask recorded after the geometric step)."""
        g = self.geometric(image=image, mask=mask) if mask is not None else self.geometric(image=image)
        img, m = g["image"], g.get("mask")
        zero_mask = img == 0
        img = self.photometric(image=img)["image"]
        img[zero_mask] = 0
        return img, m, zero_mask

    def __call__(self, image: np.ndarray, mask: np.ndarray | None = None) -> dict:
        img, m, _ = self.augment(image, mask)
        return self.finish(image=img, mask=m) if m is not None else self.finish(image=img)


def build_transform(cfg: dict, train: bool):
    """Train: :class:`TrainTransform`. Val/test: Normalize + ToTensorV2 (no random op)."""
    if not train:
        return A.Compose([normalize_op(cfg), ToTensorV2()])
    return TrainTransform(cfg)


def resolution_perturbation_processed(img256: np.ndarray, target_side: int) -> np.ndarray:
    """Processed-space resolution sensitivity test (optional P3 extra), NOT the A12 counterfactual.

    (P2.6b named this ``resolution_counterfactual``; corrected in P2.6b-fix1: A12 item 3 means the ORIGINAL-resolution crop, see
    ``btmri.data.counterfactual.resolution_counterfactual_from_raw``.) If ``target_side`` < 256: resize the 256x256 crop to
    ``target_side`` (INTER_AREA), back to 256 (INTER_LINEAR) and re-zero the pixels that were 0 in the input. Otherwise the input is
    returned unchanged, so for the no-tumor median (344 px >= 256) it is an identity. Deterministic, inference only.
    """
    if target_side >= img256.shape[0]:
        return img256
    small = cv2.resize(img256, (target_side, target_side), interpolation=cv2.INTER_AREA)
    out = cv2.resize(
        small, img256.shape[1::-1] if img256.ndim == 3 else img256.shape[::-1], interpolation=cv2.INTER_LINEAR
    )
    out[img256 == 0] = 0
    return out
