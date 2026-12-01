"""P4.1 step 7: segmentation augmentation sanity figure ``reports/figures/p4_seg_aug_check.png``.

``python -m btmri.data.seg_aug_figure``

4 fold-0 TRAIN tumor images (dev; 2 glioma, 1 meningioma, 1 pituitary, seed 42), original next to one augmented copy made by the
exact transform the U-Net trains with (``TrainTransform.augment``, image + mask together), mask outline on both.
"""

from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btmri.data.datasets import MASK_THRESHOLD, fold_split, read_gray3
from btmri.data.transforms import build_transform
from btmri.utils.config import load_seg_config
from btmri.utils.metrics_io import repo_path

OUTLINE = "#E69F00"  # Okabe-Ito orange (colour-blind safe on grey)
PER_CLASS = {"gl": 2, "me": 1, "pi": 1}


def pick(train: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names: list[str] = []
    for c, n in PER_CLASS.items():
        names += rng.choice(
            np.sort(train.loc[train["class_code"] == c, "basename"].to_numpy()), n, replace=False
        ).tolist()
    return train.set_index("basename").loc[names].reset_index()


def _panel(ax, img: np.ndarray, mask: np.ndarray) -> None:
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for cnt in cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        closed = np.concatenate([cnt, cnt[:1]])
        ax.plot(closed[:, 0, 0], closed[:, 0, 1], color=OUTLINE, lw=1.4, label="tumor mask outline")
    ax.set_xticks([0, 128, 255]), ax.set_yticks([0, 128, 255])
    ax.tick_params(labelsize=7)


def main() -> None:
    cfg = load_seg_config("configs/seg_base.yaml")
    seed = int(cfg["seed"])
    rows = pick(fold_split(0)[0], seed)
    tf = build_transform(cfg, train=True)
    tf.set_random_seed(seed)
    meta = pd.read_parquet(
        repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "processed_z_path", "mask_path"]
    ).set_index("basename")
    fig, axes = plt.subplots(len(rows), 2, figsize=(6.4, 3.0 * len(rows)))
    for r, row in enumerate(rows.itertuples()):
        img = read_gray3(repo_path(meta.at[row.basename, "processed_z_path"]))
        mask = (
            cv2.imread(str(repo_path(meta.at[row.basename, "mask_path"])), cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD
        ).astype(np.uint8)
        aug_img, aug_mask, _ = tf.augment(img, mask)
        _panel(axes[r, 0], img[:, :, 0], mask)
        _panel(axes[r, 1], aug_img[:, :, 0], aug_mask)
        axes[r, 0].set_ylabel(f"{row.class_code} / {row.plane_code}\ny (px)", fontsize=9)
    axes[0, 0].set_title("original", fontsize=10), axes[0, 1].set_title("augmented (train transform)", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("x (px)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[:1], labels[:1], loc="lower center", frameon=False, fontsize=9)
    fig.suptitle(
        "Segmentation augmentation check: mask follows the image\nfold-0 train tumor images, seed 42", fontsize=11
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = repo_path("reports/figures/p4_seg_aug_check.png")
    fig.savefig(out, dpi=cfg["standardize"]["fig_dpi"])
    print("wrote", out, rows["basename"].tolist())


if __name__ == "__main__":
    main()
