"""P2.6b step 5: ``reports/figures/p2_resolution_counterfactual_examples.png`` (illustration only; 4 DEV tumor images, seed 42).

One tumor image per class gl / me / pi plus one more; left = processed (zeroed) image, right = ``resolution_counterfactual`` at the
no-tumor dev median side (``data.resolution_reference.counterfactual_target_side_px``). No model, no test image.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btmri.data.datasets import read_gray3
from btmri.data.splits import load_folds
from btmri.data.transforms import resolution_counterfactual
from btmri.utils.metrics_io import load_config, repo_path

SEED = 42


def main() -> None:
    cfg = load_config("configs/preprocess.yaml")
    target = int(cfg["data"]["resolution_reference"]["counterfactual_target_side_px"])
    dev = load_folds()
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "processed_z_path", "orig_crop_side_px"]).set_index("basename")
    tum = dev[dev["class_code"] != "no"].sort_values("basename")
    rng = np.random.default_rng(SEED)
    names = [str(rng.choice(tum[tum["class_code"] == c]["basename"].to_numpy())) for c in ("gl", "me", "pi")]
    names.append(str(rng.choice(tum[~tum["basename"].isin(names)]["basename"].to_numpy())))
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.6))
    n_changed = 0
    for j, b in enumerate(names):
        img = read_gray3(repo_path(meta.at[b, "processed_z_path"]))[:, :, 0]
        cf = resolution_counterfactual(img, target)
        n_changed += int((cf != img).any())
        cls = tum.set_index("basename").at[b, "class_code"]
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(f"{cls}: original\nsource side {int(meta.at[b, 'orig_crop_side_px'])} px", fontsize=8)
        axes[1, j].imshow(cf, cmap="gray", vmin=0, vmax=255)
        axes[1, j].set_title(f"counterfactual at {target} px" + ("" if target < 256 else "\n(identity: target >= 256)"), fontsize=8)
        for a in axes[:, j]:
            a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"Resolution counterfactual (D-004 A12), dev tumor images, illustration only\ntarget = no-tumor dev median side {target} px; {n_changed}/4 images changed", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=3.0)
    out = repo_path("reports/figures/p2_resolution_counterfactual_examples.png")
    fig.savefig(out, dpi=cfg["standardize"]["fig_dpi"])
    print("wrote", out, names, "changed", n_changed)


if __name__ == "__main__":
    main()
