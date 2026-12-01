"""Validation-only evidence for the Grad-CAM pre-flight: a hand-check of one map and an overlay figure (fold-0 val, L1).

The hand-check recomputes the upsampled map with plain numpy (no cv2, no pytorch-grad-cam), so the numbers can be redone on paper.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from btmri.data.datasets import MASK_THRESHOLD
from btmri.location.brain import brain_mask_from_processed

CHECK_POINTS = ((0, 0), (16, 16), (128, 128), (240, 240))  # (x, y)
CLASS_NAMES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}


# ------------------------------------------------------------------ hand-check
def _bilinear_axis(n_in: int, n_out: int) -> np.ndarray:
    """(n_out, n_in) weights of linear interpolation with cv2 INTER_LINEAR's half-pixel convention and edge replication."""
    weights = np.zeros((n_out, n_in))
    for i in range(n_out):
        src = (i + 0.5) * n_in / n_out - 0.5
        src = min(max(src, 0.0), n_in - 1.0)
        lo = int(np.floor(src))
        hi = min(lo + 1, n_in - 1)
        weights[i, lo] += 1 - (src - lo)
        weights[i, hi] += src - lo
    return weights


def plain_upsample(low: np.ndarray, size: int) -> np.ndarray:
    """ReLU -> bilinear resize -> min-max to [0, 1] for one (h, w) map, in plain numpy; a constant map becomes all zero."""
    pos = np.maximum(np.asarray(low, dtype=float), 0)
    big = _bilinear_axis(pos.shape[0], size) @ pos @ _bilinear_axis(pos.shape[1], size).T
    span = big.max() - big.min()
    return (big - big.min()) / span if span > 0 else np.zeros_like(big)


def handcheck(basename: str, class_true: str, class_target: str, low: np.ndarray, up: np.ndarray) -> dict:
    """The numbers of one layer4 map: pre-ReLU grid, after ReLU, upsampled values at fixed points, and the numpy recomputation."""
    relu = np.maximum(low, 0)
    mine = plain_upsample(low, up.shape[0])
    ay, ax = np.unravel_index(int(up.argmax()), up.shape)
    py, px = np.unravel_index(int(mine.argmax()), mine.shape)
    points = [
        {
            "x": x,
            "y": y,
            "up": float(up[y, x]),
            "plain_numpy": float(mine[y, x]),
            "difference": float(up[y, x] - mine[y, x]),
        }
        for x, y in CHECK_POINTS
    ]
    return {
        "basename": basename,
        "class_true": class_true,
        "class_target": class_target,
        "layer": "layer4",
        "rows_are": "y (top to bottom), columns are x (left to right)",
        "low_pre_relu_4dp": np.round(low.astype(float), 4).tolist(),
        "low_after_relu_4dp": np.round(relu.astype(float), 4).tolist(),
        "after_relu_min": float(relu.min()),
        "after_relu_max": float(relu.max()),
        "points": points,
        "up_argmax_xy": [int(ax), int(ay)],
        "plain_numpy_argmax_xy": [int(px), int(py)],
        "max_abs_difference_whole_map": float(np.abs(up - mine).max()),
    }


# ------------------------------------------------------------------ figure
def pick_tiles(info: pd.DataFrame, tumor_per_class: int, notumor: int, seed: int) -> list[list[str]]:
    """Rows of the figure: ``tumor_per_class`` random images of each tumor class, then ``notumor`` no-tumor ones (seeded)."""
    rng = np.random.default_rng(seed)
    out = []
    for code, n in (("gl", tumor_per_class), ("me", tumor_per_class), ("pi", tumor_per_class), ("no", notumor)):
        pool = sorted(info.loc[info["class_code"] == code, "basename"])
        out.append([str(b) for b in rng.choice(pool, size=n, replace=False)])
    return out


def _tile(
    ax, image: np.ndarray, heat: np.ndarray, gt: np.ndarray | None, brain: np.ndarray, alpha: float, cmap: str
) -> None:
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.imshow(heat, cmap=cmap, vmin=0, vmax=1, alpha=alpha)
    ax.contour(brain, levels=[0.5], colors="#D55E00", linewidths=0.9, linestyles="dashed")
    if gt is not None:
        ax.contour(gt, levels=[0.5], colors="white", linewidths=1.2)
    ax.set_xticks([])
    ax.set_yticks([])


def preflight_figure(
    path: Path,
    grid: list[list[str]],
    images: dict[str, np.ndarray],
    masks: dict[str, np.ndarray | None],
    maps: dict[str, dict[str, np.ndarray]],
    titles: dict[str, str],
    alpha: float,
    cmap: str,
    dpi: int,
) -> None:
    """Two blocks (layer4, layer3) over the same images: overlay, GT mask outline on tumor images, brain outline."""
    fig = plt.figure(figsize=(19, 22))
    blocks = fig.subfigures(2, 1, hspace=0.02)
    for block, (layer, label) in zip(
        blocks, (("layer4", "layer4 (primary, 8x8 map)"), ("layer3", "layer3 (secondary, 16x16 map)"))
    ):
        axes = block.subplots(len(grid), len(grid[0]))
        block.subplots_adjust(left=0.01, right=0.9, top=0.93, bottom=0.02, hspace=0.18, wspace=0.02)
        block.suptitle(label, fontsize=15, y=0.975)
        for row, names in enumerate(grid):
            for col, name in enumerate(names):
                gt = masks[name]
                _tile(
                    axes[row, col],
                    images[name],
                    maps[layer][name],
                    gt,
                    brain_mask_from_processed(images[name]),
                    alpha,
                    cmap,
                )
                zero = " (all-zero map)" if not maps[layer][name].any() else ""
                axes[row, col].set_title(titles[name] + zero, fontsize=10)
        bar = block.colorbar(
            plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap), cax=block.add_axes([0.915, 0.15, 0.012, 0.65])
        )
        bar.set_label("Grad-CAM value (unitless, per-image min-max 0 to 1)")
    handles = [
        Line2D([], [], color="white", linewidth=1.5, label="expert tumor mask outline (tumor images)"),
        Line2D([], [], color="#D55E00", linewidth=1.5, linestyle="dashed", label="brain (head) mask outline"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.002),
        ncol=2,
        fontsize=12,
        facecolor="#555555",
        labelcolor="white",
        edgecolor="none",
    )
    fig.suptitle(
        "Grad-CAM pre-flight, fold-0 val (P3-CLS-006, target = A15 decision; images 256x256 px, "
        "one row per true class)",
        fontsize=16,
        y=1.005,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def read_images(image_paths: dict[str, Path], mask_paths: dict[str, Path | None]) -> tuple[dict, dict]:
    """Grey input images and binarized GT masks (None for no-tumor images) of the figure tiles."""
    images = {n: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for n, p in image_paths.items()}
    masks = {
        n: None if p is None else cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD
        for n, p in mask_paths.items()
    }
    return images, masks
