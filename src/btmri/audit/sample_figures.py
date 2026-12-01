"""P1.2 sample figures. ``python -m btmri.audit.sample_figures``
-> reports/figures/p1_sample_grid_class_plane.png, reports/figures/p1_sample_masks_overlay.png

Why (rubric step 1, "inspect samples"): look at the data before modelling. Both figures use TRAIN images only and the
sample seed from configs/audit.yaml; every number in a tile title comes from metadata.parquet.

Captions
- p1_sample_grid_class_plane.png: 4 classes (rows) x 3 planes x 3 random train images; tile title = file name, WxH, PIL mode.
- p1_sample_masks_overlay.png: 3 tumor classes x 3 planes x 2 train images; vermillion contour = mask (binarised at 127),
  blue cross = mask centroid; tile title = mask area as % of image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from btmri.data.labels import CLASS_CODES, PLANE_CODES
from btmri.utils.metrics_io import load_config, repo_path

CONTOUR, CENTROID = "#D55E00", "#56B4E9"  # Okabe-Ito vermillion / sky blue (colour-blind safe)


def pick(df: pd.DataFrame, cls: str, plane: str, n: int, seed: int) -> pd.DataFrame:
    """n random train images of one class x plane, reproducible from the seed."""
    g = df[(df["split"] == "train") & (df["class_code"] == cls) & (df["plane_code"] == plane)]
    return g.sample(n=n, random_state=seed).sort_values("index")


def grid_figure(df: pd.DataFrame, raw: Path, seed: int, out: Path) -> None:
    fig = plt.figure(figsize=(21, 10.5))
    outer = fig.add_gridspec(1, 3, wspace=0.06)
    classes = list(CLASS_CODES)
    for pi, plane in enumerate(PLANE_CODES):
        inner = outer[pi].subgridspec(len(classes), 3, wspace=0.04, hspace=0.38)
        for ci, cls in enumerate(classes):
            for k, r in enumerate(pick(df, cls, plane, 3, seed).itertuples()):
                ax = fig.add_subplot(inner[ci, k])
                ax.imshow(Image.open(raw / r.rel_path).convert("L"), cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(
                    f"{r.basename.replace('brisc2025_', '').replace('.jpg', '')}\n{r.width}×{r.height} {r.pil_mode}",
                    fontsize=6.5,
                )
                if pi == 0 and k == 0:
                    ax.set_ylabel(CLASS_CODES[cls], fontsize=12)
                if ci == 0 and k == 1:
                    ax.annotate(
                        f"{PLANE_CODES[plane]} ({plane})",
                        xy=(0.5, 1.5),
                        xycoords="axes fraction",
                        ha="center",
                        fontsize=13,
                        fontweight="bold",
                    )
    fig.suptitle(
        "BRISC 2025 train: 3 random images per class (rows) × plane (column groups); tile = name, width×height, PIL mode",
        fontsize=13,
        y=0.99,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def overlay_figure(df: pd.DataFrame, raw: Path, seed: int, binarize: int, out: Path) -> None:
    classes = [c for c in CLASS_CODES if c != "no"]
    fig, axes = plt.subplots(len(classes), 6, figsize=(20, 10.5))
    for ci, cls in enumerate(classes):
        for pi, plane in enumerate(PLANE_CODES):
            for k, r in enumerate(pick(df, cls, plane, 2, seed).itertuples()):
                ax = axes[ci, pi * 2 + k]
                ax.imshow(Image.open(raw / r.rel_path).convert("L"), cmap="gray", vmin=0, vmax=255)
                m = (np.asarray(Image.open(raw / r.mask_rel_path)) > binarize).astype(np.uint8)
                for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                    c = c[:, 0, :]
                    ax.plot(c[:, 0], c[:, 1], color=CONTOUR, lw=1.4)
                ax.plot(
                    r.mask_centroid_x_norm * m.shape[1],
                    r.mask_centroid_y_norm * m.shape[0],
                    "x",
                    color=CENTROID,
                    ms=9,
                    mew=2,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(
                    f"{CLASS_CODES[cls]} · {plane} · {r.index:05d}\nmask area {r.mask_area_pct:.2f}% of image",
                    fontsize=8,
                )
    fig.legend(
        handles=[
            Line2D([0], [0], color=CONTOUR, lw=2, label="mask contour (>127)"),
            Line2D([0], [0], marker="x", color=CENTROID, lw=0, ms=9, mew=2, label="mask centroid"),
        ],
        loc="lower center",
        ncol=2,
        fontsize=11,
    )
    fig.suptitle("BRISC 2025 train: mask overlays, 2 random images per tumor class × plane", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    df = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    raw, seed = repo_path(cfg["paths"]["raw_dir"]), cfg["metadata"]["sample_seed"]
    grid_figure(df, raw, seed, repo_path("reports/figures/p1_sample_grid_class_plane.png"))
    overlay_figure(
        df, raw, seed, cfg["metadata"]["mask_binarize"], repo_path("reports/figures/p1_sample_masks_overlay.png")
    )
    print("wrote figures")


if __name__ == "__main__":
    main()
