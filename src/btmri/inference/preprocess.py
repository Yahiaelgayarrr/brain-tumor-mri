"""Upload -> the 256x256 image the models were trained on, plus the geometry needed to map results back.

Why: a model is only the evaluated model if it sees the same pixels. So nothing here re-implements P2: the grayscale conversion is
``standardize.gray_from_pil`` and the crop, pad, resize and background zeroing are ``standardize.standardize_one`` (D-004 as amended
A9/A12), called with the parameters stored next to the model weights. The parity run proves the result equals the saved P2 PNGs.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from btmri.preprocessing.standardize import gray_from_pil, standardize_one
from btmri.utils.metrics_io import load_config, repo_path

DEFAULT_CONFIG = "configs/p6_inference.yaml"
ROTATIONS = (0, 90, 180, 270)
ImageInput = Union[str, Path, bytes, bytearray, Image.Image, np.ndarray]


class InputError(ValueError):
    """The upload cannot be used (unsupported, unreadable or empty). The message is meant to be shown to the user."""


@dataclass(frozen=True)
class Upload:
    """A decoded upload. ``gray`` is uint8 HxW, already rotated; the rest describes what arrived."""

    gray: np.ndarray
    source_type: str
    format: str | None
    mode: str | None
    uploaded_shape: tuple[int, int]
    rotate: int


@dataclass(frozen=True)
class Processed:
    """Model input and the geometry that links it to the (rotated) original image.

    ``processed`` (zeroed, 256x256) is what all three models read; ``unzeroed`` is the P2 crop before background zeroing.
    ``crop_box`` is (x0, y0, x1, y1) with x1/y1 exclusive, in original pixels. The crop is padded by ``pad`` to a square of
    ``square_side`` pixels and resized to 256, so ``scale = 256 / square_side``.
    """

    processed: np.ndarray
    unzeroed: np.ndarray
    original: np.ndarray
    crop_box: tuple[int, int, int, int]
    pad: dict[str, int]
    square_side: int
    scale: float
    interp: str
    original_shape: tuple[int, int]
    fallback: bool
    fallback_reason: str | None
    contour_area_frac: float
    upload: Upload


def input_settings(config_path: str | Path = DEFAULT_CONFIG) -> dict:
    return load_config(repo_path(config_path))["input"]


def _decode_pil(im: Image.Image, allowed_modes: list[str]) -> np.ndarray:
    """Mode check, then the P2 grayscale conversion. Truncated files only fail here, when the pixels are read."""
    if im.mode not in allowed_modes:
        raise InputError(f"unsupported image mode {im.mode!r}; use an 8-bit grayscale or colour PNG/JPEG")
    if 0 in im.size:
        raise InputError("the image is empty")
    try:
        return gray_from_pil(im)
    except (OSError, SyntaxError, ValueError) as exc:
        raise InputError(f"the image could not be read: {exc}") from exc


def _decode_bytes(data: bytes, settings: dict) -> tuple[np.ndarray, str, str]:
    if not data:
        raise InputError("the file is empty")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in settings["allowed_formats"]:
                raise InputError(f"unsupported file format {im.format!r}; use PNG or JPEG")
            return _decode_pil(im, settings["allowed_modes"]), im.format, im.mode
    except InputError:
        raise
    except (
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:  # UnidentifiedImageError is an OSError
        raise InputError(f"the file is not a readable image: {exc}") from exc


def _decode_array(a: np.ndarray) -> np.ndarray:
    """uint8 HxW, HxWx1, HxWx3 (RGB) or HxWx4 (RGBA). Other dtypes are refused rather than silently rescaled."""
    if a.dtype != np.uint8:
        raise InputError(f"unsupported array dtype {a.dtype}; expected uint8")
    if a.size == 0:
        raise InputError("the image is empty")
    if a.ndim == 2:
        return a.copy()
    if a.ndim == 3 and a.shape[2] == 1:
        return a[:, :, 0].copy()
    if a.ndim == 3 and a.shape[2] in (3, 4):
        return gray_from_pil(Image.fromarray(a))
    raise InputError(f"unsupported array shape {a.shape}")


def load_upload(image: ImageInput, rotate: int = 0, settings: dict | None = None) -> Upload:
    """Validate and decode a path, bytes, PIL image or numpy array, then rotate clockwise by ``rotate`` degrees.

    Why rotate here and not later: the user's correction applies to the picture they uploaded, so preprocessing and every output
    refer to the rotated picture. EXIF orientation tags are not applied, because P2 did not apply them either.
    """
    if rotate not in ROTATIONS:
        raise InputError(f"rotate must be one of {ROTATIONS} (degrees clockwise), got {rotate!r}")
    settings = settings or input_settings()
    fmt = mode = None
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise InputError(f"file not found: {path.name}")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise InputError(f"the file could not be read: {exc}") from exc
        kind, (gray, fmt, mode) = "path", _decode_bytes(data, settings)
    elif isinstance(image, (bytes, bytearray)):
        kind, (gray, fmt, mode) = "bytes", _decode_bytes(bytes(image), settings)
    elif isinstance(image, Image.Image):
        kind, gray, fmt, mode = "pil", _decode_pil(image, settings["allowed_modes"]), image.format, image.mode
    elif isinstance(image, np.ndarray):
        kind, gray = "array", _decode_array(image)
    else:
        raise InputError(
            f"unsupported input type {type(image).__name__}; give a path, bytes, a PIL image or a numpy array"
        )
    shape = (int(gray.shape[0]), int(gray.shape[1]))
    if rotate:
        gray = np.ascontiguousarray(np.rot90(gray, k=-(rotate // 90)))  # negative k = clockwise (as P5's rot90cw)
    return Upload(gray, kind, fmt, mode, shape, int(rotate))


def preprocess_gray(upload: Upload, params: dict) -> Processed:
    """Run the P2 single-image transform (no mask exists at inference) and keep its geometry."""
    r = standardize_one(upload.gray, None, params)
    if "image_z" not in r:
        raise ValueError("background zeroing is disabled in these parameters; the models were trained on zeroed images")
    box = (r["crop_x0"], r["crop_y0"], r["crop_x1"], r["crop_y1"])
    pad = {k.removeprefix("pad_"): int(r[k]) for k in ("pad_top", "pad_bottom", "pad_left", "pad_right")}
    side = max(box[2] - box[0], box[3] - box[1])
    h, w = upload.gray.shape
    return Processed(
        processed=r["image_z"],
        unzeroed=r["image"],
        original=upload.gray,
        crop_box=tuple(int(v) for v in box),
        pad=pad,
        square_side=int(side),
        scale=float(r["scale"]),
        interp=r["interp"],
        original_shape=(int(h), int(w)),
        fallback=bool(r["fallback"]),
        fallback_reason=r["fallback_reason"],
        contour_area_frac=float(r["contour_area_frac"]),
        upload=upload,
    )


def model_params(config_path: str | Path = DEFAULT_CONFIG) -> dict:
    """The ``standardize`` section saved with the classifier weights (the parameters its training images were made with)."""
    cfg = load_config(repo_path(config_path))
    model_cfg = repo_path(cfg["paths"]["models_dir"]) / cfg["classifier"]["run_id"] / "config.yaml"
    return load_config(model_cfg)["standardize"]


def preprocess_upload(image: ImageInput, rotate: int = 0, params: dict | None = None) -> Processed:
    """Decode, validate, rotate and preprocess one upload."""
    return preprocess_gray(load_upload(image, rotate), params or model_params())
