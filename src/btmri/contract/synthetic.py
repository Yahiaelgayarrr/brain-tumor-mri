"""Deterministic synthetic inputs for the model contract (P8a.4, Brief C5, D-022).

These are NOT MRI data and say nothing about clinical performance. They exist so that CI can run the released models on
inputs that need no dataset image (L1: nothing from the dataset, and in particular no test image, is involved). Each
generator is pure numpy with a fixed seed. The pixels, not the PNG bytes, are what the golden file pins (PNG
compression can differ between library versions), so any change to a generator must change ``GENERATOR_VERSION``.

The cases were chosen by running the models once on candidates and keeping those whose decisions are far from every
threshold (``MIN_MARGIN``): that keeps the golden file stable across CPUs. Choosing synthetic inputs this way is
allowed; they are not data.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image

GENERATOR_VERSION = "1.0"
MIN_MARGIN = 0.05  # every decision of a kept case is at least this far from its threshold


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    return yy, xx


def blank() -> np.ndarray:
    """All zeros, 256x256: no brain region at all (fallback path)."""
    return np.zeros((256, 256), np.uint8)


def noise() -> np.ndarray:
    """Uniform noise 0..255, 256x256, seed 1001."""
    return np.random.default_rng(1001).integers(0, 256, (256, 256), dtype=np.uint8)


def head() -> np.ndarray:
    """A smooth "head-like" ellipse (288 rows x 256 columns): bright centre fading to a dim rim on a black
    background."""
    h, w = 288, 256
    yy, xx = _grid(h, w)
    r2 = ((yy - 150) / 120.0) ** 2 + ((xx - 128) / 100.0) ** 2
    inside = r2 <= 1.0
    img = np.where(inside, 150.0 - 90.0 * r2, 0.0)
    img = img + np.where(inside, np.random.default_rng(1002).normal(0.0, 2.0, (h, w)), 0.0)  # faint texture, seed 1002
    return np.clip(img, 0, 255).astype(np.uint8)


def head_blob(
    amplitude: float = 140.0, radius: float = 16.0, centre: tuple[float, float] = (150.0, 128.0)
) -> np.ndarray:
    """:func:`head` plus a bright compact Gaussian blob (a stand-in for a lesion), at ``centre`` = (row, column)."""
    base = head().astype(np.float64)
    yy, xx = _grid(*base.shape)
    blob = amplitude * np.exp(-(((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / (2.0 * (radius / 2.0) ** 2)))
    inside = base > 0
    return np.clip(np.where(inside, base + blob, 0.0), 0, 255).astype(np.uint8)


def head_blob_left() -> np.ndarray:
    """A larger blob left of centre and a little above it (another location sentence than the central blob)."""
    return head_blob(amplitude=140.0, radius=24.0, centre=(130.0, 90.0))


def disc_dim() -> np.ndarray:
    """A flat dim disc (radius 60 px, grey value 100) on black, 256x256: the models call it "no tumor"."""
    yy, xx = _grid(256, 256)
    return np.where(np.hypot(yy - 128.0, xx - 128.0) < 60.0, 100, 0).astype(np.uint8)


def head_blob_rot90() -> np.ndarray:
    """The blob case rotated 90 degrees clockwise (``np.rot90(k=-1)``)."""
    return np.ascontiguousarray(np.rot90(head_blob(), k=-1))


def tiny() -> np.ndarray:
    """The blob case reduced to 64x64 by 4x4 block means: below the minimum short side (small_input warning)."""
    big = head_blob()[:, 32:224]  # 288x192 -> 72x48 blocks
    h, w = (big.shape[0] // 4) * 4, (big.shape[1] // 4) * 4
    return big[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3)).astype(np.uint8)[:64, :48]


def head_blob_rgb() -> np.ndarray:
    """The blob case as an RGB image with slightly different channel gains (exercises the colour -> gray conversion)."""
    g = head_blob().astype(np.float64)
    return np.stack([g * 1.0, g * 0.8, g * 0.6], axis=-1).clip(0, 255).astype(np.uint8)


def corrupt_bytes() -> bytes:
    """A PNG signature followed by random bytes: not a readable image."""
    return b"\x89PNG\r\n\x1a\n" + np.random.default_rng(1003).integers(0, 256, 200, dtype=np.uint8).tobytes()


@dataclass(frozen=True)
class Case:
    """One contract input. ``array`` is the image (None for the byte-level case); ``raw`` the file bytes of the corrupt
    case."""

    name: str
    description: str
    make: Callable[[], np.ndarray] | None = None
    raw: Callable[[], bytes] | None = None

    def pixels(self) -> np.ndarray | None:
        return None if self.make is None else self.make()

    def file_bytes(self) -> bytes:
        """The bytes a user would upload: a PNG of the pixels (or the corrupt bytes)."""
        if self.raw is not None:
            return self.raw()
        buffer = io.BytesIO()
        Image.fromarray(self.make()).save(buffer, format="PNG")
        return buffer.getvalue()

    def pixel_sha256(self) -> str:
        """sha256 of the pixels (shape, dtype and data), or of the raw bytes: stable across PNG encoders."""
        arr = self.pixels()
        if arr is None:
            return hashlib.sha256(self.raw()).hexdigest()
        return hashlib.sha256(f"{arr.shape}|{arr.dtype}|".encode() + arr.tobytes()).hexdigest()


CASES: tuple[Case, ...] = (
    Case("blank", "all-zero 256x256 image", make=blank),
    Case("noise", "uniform noise 256x256, seed 1001", make=noise),
    Case("disc_dim", "flat dim disc, 256x256 (a no-tumor answer)", make=disc_dim),
    Case("head_blob", "head-like ellipse with a bright compact blob in the centre", make=head_blob),
    Case("head_blob_left", "ellipse with a larger blob left of centre", make=head_blob_left),
    Case("head_blob_rot90", "the blob case rotated 90 degrees clockwise", make=head_blob_rot90),
    Case("tiny", "64x48 reduction of the blob case", make=tiny),
    Case("head_blob_rgb", "the blob case as an RGB image", make=head_blob_rgb),
    Case("corrupt", "PNG signature + random bytes", raw=corrupt_bytes),
)
