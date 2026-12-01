"""P2.6 step 5: augmentation sanity figure ``reports/figures/p2_augmentation_pairs.png`` (dev tumor images only, seed 42).

Eight images (2 each of gl / me / pi + 2 more) x (original + 3 augmentations), tumor-mask contour drawn on every panel: if the
contour hugs the same tissue after rotation / scale / flip, image and mask were transformed together (L6). P2.6b: the train transform now
includes Downscale and re-zeroes the background, so the background must stay black in every augmented panel.
"""

from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btmri.data.datasets import SegmentationDataset, fold_split
from btmri.data.transforms import build_transform
from btmri.utils.metrics_io import load_config, repo_path

SEED, N_AUG = 42, 3


def pick_images(dev: pd.DataFrame, seed: int = SEED) -> list[str]:
    """2 tumor images per class gl/me/pi plus 2 more tumor images, all random with ``seed`` from dev rows."""
    rng = np.random.default_rng(seed)
    tum = dev[dev["class_code"].ne("no")].sort_values("basename")
    chosen: list[str] = []
    for c in ("gl", "me", "pi"):
        chosen += list(rng.choice(tum[tum["class_code"] == c]["basename"].to_numpy(), 2, replace=False))
    rest = tum[~tum["basename"].isin(chosen)]["basename"].to_numpy()
    return chosen + list(rng.choice(rest, 2, replace=False))


def denorm(t, cfg: dict) -> np.ndarray:
    """Normalized 3xHxW tensor -> uint8 HxW (channel 0; the 3 channels are identical before augmentation)."""
    m, s = cfg["data"]["imagenet"]["mean"][0], cfg["data"]["imagenet"]["std"][0]
    return np.clip((t[0].numpy() * s + m) * 255, 0, 255).astype(np.uint8)


def main() -> None:
    cfg = load_config("configs/preprocess.yaml")
    dev = pd.concat(fold_split(0))
    names = pick_images(dev)
    rows = dev[dev["basename"].isin(names)].set_index("basename").loc[names].reset_index()
    plain = SegmentationDataset(rows, cfg, build_transform(cfg, train=False))
    aug_t = build_transform(cfg, train=True)
    aug_t.set_random_seed(SEED)
    aug = SegmentationDataset(rows, cfg, aug_t)
    fig, axes = plt.subplots(len(names), 1 + N_AUG, figsize=(2.6 * (1 + N_AUG), 2.6 * len(names)))
    for r in range(len(names)):
        for c in range(1 + N_AUG):
            img, mask, _ = (plain if c == 0 else aug)[r]
            im, mk = denorm(img, cfg), (mask[0].numpy() > 0.5).astype(np.uint8)
            ax = axes[r, c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            for cnt in cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                ax.plot(cnt[:, 0, 0], cnt[:, 0, 1], color="#E69F00", lw=1.2)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title("original" if c == 0 else f"augmentation {c}", fontsize=10)
            if c == 0:
                ax.set_ylabel(rows.at[r, "class_code"] + " / " + rows.at[r, "plane_code"], fontsize=10)
    fig.suptitle(
        "Augmentation sanity: A12 train transform (incl. Downscale, background re-zeroed)\ndev tumor images, orange = tumor mask contour (seed 42); rows: class / plane",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = repo_path("reports/figures/p2_augmentation_pairs.png")
    fig.savefig(out, dpi=cfg["standardize"]["fig_dpi"])
    print("wrote", out, names)


if __name__ == "__main__":
    main()
