"""P2.2 review figures: before/after sample sheet and the dedicated low-brain-fraction sheet (colour-blind-safe overlays)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btmri.preprocessing.standardize import load_gray, load_mask
from btmri.utils.metrics_io import repo_path

BOX, MASK = "#E69F00", "#56B4E9"  # Okabe-Ito orange / sky blue
PLANES, CLASSES = ("ax", "co", "sa"), ("gl", "me", "pi", "no")


def _pair(axs, r, raw: Path, root: Path, note: str = "") -> None:
    """Left: raw image + crop box (+ mask contour); right: processed image (+ mask contour)."""
    a, b = axs
    a.imshow(load_gray(raw / r.rel_path), cmap="gray", vmin=0, vmax=255)
    a.add_patch(
        plt.Rectangle(
            (r.crop_x0 - 0.5, r.crop_y0 - 0.5), r.crop_x1 - r.crop_x0, r.crop_y1 - r.crop_y0, fill=False, ec=BOX, lw=1.2
        )
    )
    b.imshow(load_gray(root / r.processed_path), cmap="gray", vmin=0, vmax=255)
    if isinstance(r.mask_path, str):
        a.contour(load_mask(raw / r.mask_rel_path).astype(float), levels=[0.5], colors=MASK, linewidths=0.8)
        b.contour(load_gray(root / r.mask_path).astype(float) > 127, levels=[0.5], colors=MASK, linewidths=0.8)
    tail = r.basename.replace("brisc2025_", "").replace("_t1.jpg", "")
    a.set_title(f"{tail} {r.class_code}/{r.plane_code}{note}", fontsize=5.5)
    b.set_title(f"x{r.scale:.2f} {r.interp}" + (f" FALLBACK:{r.fallback_reason}" if r.fallback else ""), fontsize=5.5)
    for ax in axs:
        ax.axis("off")


def _sheet(rows: pd.DataFrame, notes: list[str], path: Path, title: str, cfg: dict, ncols_pairs: int = 4) -> None:
    n = len(rows)
    nr = int(np.ceil(n / ncols_pairs))
    fig, axs = plt.subplots(nr, ncols_pairs * 2, figsize=(ncols_pairs * 3.2, nr * 1.75 + 0.6), squeeze=False)
    raw, root = repo_path(cfg["paths"]["raw_dir"]), repo_path("")
    for i, (r, note) in enumerate(zip(rows.itertuples(), notes)):
        _pair(axs[i // ncols_pairs, 2 * (i % ncols_pairs) : 2 * (i % ncols_pairs) + 2], r, raw, root, note)
    for j in range(n, nr * ncols_pairs):
        for ax in axs[j // ncols_pairs, 2 * (j % ncols_pairs) : 2 * (j % ncols_pairs) + 2]:
            ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.legend(
        handles=[
            plt.Line2D([], [], color=BOX, label="crop box (raw, left)"),
            plt.Line2D([], [], color=MASK, label="tumor mask contour"),
        ],
        loc="lower center",
        ncol=2,
        fontsize=7,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=cfg["standardize"]["fig_dpi"])
    plt.close(fig)


def make_figures(meta: pd.DataFrame, cfg: dict) -> None:
    """p2_preprocess_before_after.png (1 random per class x plane, every fallback up to 8, 4 worst fg_outside) and p2_lowbrain_review.png."""
    out = repo_path(cfg["standardize"]["figures_dir"])
    rng = np.random.default_rng(cfg["seed"])
    picks: dict[str, str] = {}
    for c in CLASSES:
        for p in PLANES:
            pool = meta[(meta.class_code == c) & (meta.plane_code == p)].sort_values("basename")
            picks.setdefault(pool.iloc[int(rng.integers(len(pool)))]["basename"], f" [random {c}/{p}]")
    for b in meta[meta.fallback].sort_values("basename")["basename"].head(8):
        picks.setdefault(b, " [fallback]")
    for b in meta.nlargest(4, "fg_outside_crop_frac")["basename"]:
        picks.setdefault(b, " [worst fg-outside]")
    sel = meta.set_index("basename").loc[list(picks)].reset_index()
    sel["rel_path"] = sel["rel_path"]
    _sheet(
        sel,
        [v for v in picks.values()],
        out / "p2_preprocess_before_after.png",
        "P2.2 before | after standardization (orange = crop box, blue = tumor mask); title note = why the image was picked",
        cfg,
    )
    low = meta[meta.brain_frac < cfg["standardize"]["low_brain_frac"]].sort_values("brain_frac")
    _sheet(
        low,
        [f" bf={v:.2f}" for v in low["brain_frac"]],
        out / "p2_lowbrain_review.png",
        f"P2.2 all {len(low)} images with brain_frac < {cfg['standardize']['low_brain_frac']}: raw + crop box | processed",
        cfg,
    )
