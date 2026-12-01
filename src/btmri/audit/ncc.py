"""Normalized cross-correlation (NCC) with the 8 dihedral transforms, on GPU (D-005, tier 1).

Method, step by step (identical for every image, so non-anatomical differences cancel out):
1. decode with PIL, ``.convert("L")`` (grayscale uint8);
2. ``cv2.resize`` to 64x64 with INTER_AREA. Non-square images are squashed to a square on purpose: the same
   treatment for all images, and a re-cropped copy of one slice still lands close to the original;
3. float32 vector, subtract the mean, divide by the L2 norm. The dot product of two such vectors IS the NCC
   (Pearson correlation of pixels), invariant to brightness offset and contrast scale;
4. a pair's score is the MAXIMUM over the dihedral group D4 (4 rotations x optional horizontal flip), because a
   duplicate may be a flipped or rotated copy.

D4 names (``T`` is applied to image b so that it aligns with image a; score = x_a . T(x_b)):
``id, rot90, rot180, rot270`` (counter-clockwise, ``np.rot90``/``torch.rot90`` convention) and
``flipH, flipH_rot90, flipH_rot180, flipH_rot270`` where ``flipH_rotK`` means rotate by K degrees, THEN flip
horizontally (reverse the columns). Reflections are involutions; rot90 and rot270 are inverses of each other.

float32 with TF32 off is deliberate: fp16 rounding (~1e-3) could move pairs across the 0.985 / 0.99 thresholds.
Zero-norm (constant) images cannot be normalised: they are flagged, given a zero vector and excluded from pairs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

TRANSFORMS: tuple[str, ...] = (
    "id",
    "rot90",
    "rot180",
    "rot270",
    "flipH",
    "flipH_rot90",
    "flipH_rot180",
    "flipH_rot270",
)
INVERSE = {
    "id": "id",
    "rot90": "rot270",
    "rot180": "rot180",
    "rot270": "rot90",
    "flipH": "flipH",
    "flipH_rot90": "flipH_rot90",
    "flipH_rot180": "flipH_rot180",
    "flipH_rot270": "flipH_rot270",
}


def apply_np(img: np.ndarray, name: str) -> np.ndarray:
    """Apply a named D4 transform to a 2-D (H, W) array (numpy reference implementation)."""
    k = {"id": 0, "rot90": 1, "rot180": 2, "rot270": 3}.get(name.replace("flipH_", "").replace("flipH", "id"), None)
    if k is None:
        raise ValueError(name)
    out = np.rot90(img, k)
    return np.ascontiguousarray(out[:, ::-1]) if name.startswith("flipH") else np.ascontiguousarray(out)


def apply_torch(x: torch.Tensor, name: str) -> torch.Tensor:
    """Same transform on a batch (B, H, W) tensor; must agree with :func:`apply_np` (tested)."""
    k = {"id": 0, "rot90": 1, "rot180": 2, "rot270": 3}[name.replace("flipH_", "").replace("flipH", "id")]
    out = torch.rot90(x, k, dims=(1, 2)) if k else x
    return torch.flip(out, dims=(2,)) if name.startswith("flipH") else out


def to_small(gray: np.ndarray, size: int = 64) -> np.ndarray:
    """Grayscale uint8 (H, W) -> size x size uint8 via INTER_AREA (the display/NCC base image)."""
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def normalise(small: np.ndarray) -> tuple[np.ndarray, bool]:
    """Mean-centre and L2-normalise a small image to a float32 vector; (zeros, False) if the norm is ~0."""
    v = small.astype(np.float32).reshape(-1)
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.zeros_like(v), False
    return (v / n).astype(np.float32), True


def vectorise(gray: np.ndarray, size: int = 64) -> tuple[np.ndarray, bool]:
    """Full pipeline for one grayscale image: resize -> normalise. Returns (vector, ok)."""
    return normalise(to_small(gray, size))


def setup_gpu(allow_tf32: bool = False) -> torch.device:
    """Pick the GPU and pin float32 matmul precision (TF32 off by default)."""
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stack_transforms(X: torch.Tensor, size: int) -> list[torch.Tensor]:
    """The 8 transformed copies of all images, each flattened to (N, size*size)."""
    imgs = X.reshape(-1, size, size)
    return [apply_torch(imgs, t).contiguous().reshape(len(X), -1) for t in TRANSFORMS]


def pair_scores(A: torch.Tensor, B: torch.Tensor, size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise max-over-D4 score of A[i] vs B[i] (both (M, size*size)); returns (score, transform index)."""
    best = torch.full((len(A),), -2.0, device=A.device)
    arg = torch.zeros(len(A), dtype=torch.long, device=A.device)
    for ti, TB in enumerate(_stack_transforms(B, size)):
        s = (A * TB).sum(1)
        upd = s > best
        best = torch.where(upd, s, best)
        arg = torch.where(upd, torch.full_like(arg, ti), arg)
    return best, arg


def best_transform(xa: np.ndarray, xb: np.ndarray, size: int = 64) -> tuple[float, str]:
    """(NCC, transform name) of two normalised vectors on CPU; convenience for tests and spot checks."""
    s, a = pair_scores(torch.from_numpy(xa)[None], torch.from_numpy(xb)[None], size)
    return float(s[0]), TRANSFORMS[int(a[0])]


@dataclass
class NccResult:
    """Output of :func:`all_pairs`."""

    pairs: dict[str, np.ndarray]  # idx_a, idx_b, ncc, transform (index) for i<j with ncc >= keep_min
    nn_any: np.ndarray  # best NCC to any other valid image
    nn_any_idx: np.ndarray
    nn_any_t: np.ndarray
    nn_train: np.ndarray  # best NCC to a TRAIN image (self excluded)
    nn_train_idx: np.ndarray
    nn_train_t: np.ndarray
    seconds: float


def all_pairs(
    X: np.ndarray,
    valid: np.ndarray,
    is_train: np.ndarray,
    keep_min: float,
    chunk_rows: int = 1024,
    size: int = 64,
    device: torch.device | None = None,
) -> NccResult:
    """Max-over-D4 NCC of every image against every other, in row chunks on the GPU.

    For each of the 8 transforms t and a chunk of rows, ``S_t = X[chunk] @ T_t(X).T``; a running max and argmax
    over t is kept (earliest transform wins ties). Self-pairs are removed (diagonal); invalid (zero-norm) images
    never match. Only i<j pairs with score >= keep_min are returned, plus per-image nearest neighbours (overall
    and restricted to train images).
    """
    device = device or setup_gpu(False)
    N = len(X)
    Xg = torch.from_numpy(X).to(device)
    TX = _stack_transforms(Xg, size)
    validg = torch.from_numpy(valid).to(device)
    train_g = torch.from_numpy(is_train & valid).to(device)
    ia, ib, sc, tr = [], [], [], []
    nn = {k: np.zeros(N, np.float32) for k in ("any", "train")}
    nni = {k: np.zeros(N, np.int64) for k in ("any", "train")}
    nnt = {k: np.zeros(N, np.int64) for k in ("any", "train")}
    t0 = time.time()
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        chunk = Xg[r0:r1]
        best = torch.full((r1 - r0, N), -2.0, device=device)
        arg = torch.zeros((r1 - r0, N), dtype=torch.int8, device=device)
        for ti, T in enumerate(TX):
            S = chunk @ T.T
            upd = S > best
            best = torch.where(upd, S, best)
            arg = torch.where(upd, torch.tensor(ti, dtype=torch.int8, device=device), arg)
        rows = torch.arange(r0, r1, device=device)
        best[torch.arange(r1 - r0, device=device), rows] = -2.0  # self-pairs out
        best[:, ~validg] = -2.0
        best[~validg[r0:r1], :] = -2.0
        for key, colmask in (("any", validg), ("train", train_g)):
            masked = best.masked_fill(~colmask[None, :], -2.0)
            v, j = masked.max(1)
            nn[key][r0:r1] = v.cpu().numpy()
            nni[key][r0:r1] = j.cpu().numpy()
            nnt[key][r0:r1] = arg[torch.arange(r1 - r0, device=device), j].long().cpu().numpy()
        upper = torch.arange(N, device=device)[None, :] > rows[:, None]
        sel = (best >= keep_min) & upper
        ii, jj = torch.nonzero(sel, as_tuple=True)
        ia.append((ii + r0).cpu().numpy())
        ib.append(jj.cpu().numpy())
        sc.append(best[ii, jj].cpu().numpy())
        tr.append(arg[ii, jj].long().cpu().numpy())
        done = r1 / N
        el = time.time() - t0
        print(f"  NCC rows {r1}/{N}  elapsed {el:.1f}s  ETA {el / done * (1 - done):.1f}s", flush=True)
    cat = lambda xs: np.concatenate(xs) if xs else np.array([])  # noqa: E731
    pairs = {
        "idx_a": cat(ia).astype(np.int64),
        "idx_b": cat(ib).astype(np.int64),
        "ncc": cat(sc).astype(np.float32),
        "transform": cat(tr).astype(np.int64),
    }
    return NccResult(
        pairs, nn["any"], nni["any"], nnt["any"], nn["train"], nni["train"], nnt["train"], time.time() - t0
    )
