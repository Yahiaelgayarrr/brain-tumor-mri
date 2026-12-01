"""P2.6b-fix1 step 4: ``reports/figures/p2_resolution_counterfactual_examples.png`` (illustration only; 4 DEV tumor images, seed 42).

Rows: one tumor image per class gl / me / pi plus one more. Columns: standard | A1 (raw-space counterfactual at the no-tumor dev median
side) | A2 (A1 + JPEG q90) | |A1 - standard| x 10 (difference, amplified). Titles carry the source side and the target. No model, no test image.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btmri.data.counterfactual import padded_side, resolution_counterfactual_from_raw
from btmri.data.splits import load_folds
from btmri.utils.metrics_io import load_config, repo_path

SEED = 42


def main() -> None:
    cfg = load_config("configs/preprocess.yaml")
    cf = cfg["data"]["resolution_reference"]["counterfactual"]
    target = int(cf["target_side"])
    dev = load_folds()
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"])).set_index("basename")
    tum = dev[dev["class_code"] != "no"].sort_values("basename")
    rng = np.random.default_rng(SEED)
    names = [str(rng.choice(tum[tum["class_code"] == c]["basename"].to_numpy())) for c in ("gl", "me", "pi")]
    names.append(str(rng.choice(tum[~tum["basename"].isin(names)]["basename"].to_numpy())))
    fig, axes = plt.subplots(4, 4, figsize=(10, 11))
    for i, b in enumerate(names):
        row = meta.loc[b]
        std = cv2.imread(str(repo_path(row["processed_z_path"])), cv2.IMREAD_GRAYSCALE)
        a1 = resolution_counterfactual_from_raw(row, target, cf["variants"]["A1"]["jpeg_quality"], cfg)
        a2 = resolution_counterfactual_from_raw(row, target, cf["variants"]["A2"]["jpeg_quality"], cfg)
        diff = np.clip(np.abs(a1.image.astype(int) - std.astype(int)) * 10, 0, 255).astype(np.uint8)
        side = padded_side(row)
        cls = row["class_code"]
        panels = [
            (std, f"{cls}: standard\nsource side {side} px"),
            (a1.image, f"A1 at {target} px" + (" (identity)" if a1.identity else "")),
            (
                a2.image,
                f"A2 (A1 + JPEG q{cf['variants']['A2']['jpeg_quality']})" + (" (identity)" if a2.identity else ""),
            ),
            (diff, f"|A1 - standard| x 10\nmean {np.abs(a1.image.astype(int) - std).mean():.2f} gray levels"),
        ]
        for j, (im, title) in enumerate(panels):
            axes[i, j].imshow(im, cmap="gray", vmin=0, vmax=255)
            axes[i, j].set_title(title, fontsize=8)
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
    fig.suptitle(
        f"Raw-space resolution counterfactual (D-004 A12 item 3), dev tumor images, illustration only\ntarget = no-tumor dev median original crop side {target} px; "
        "grayscale panels: 256x256 network input",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.0)
    out = repo_path("reports/figures/p2_resolution_counterfactual_examples.png")
    fig.savefig(out, dpi=cfg["standardize"]["fig_dpi"])
    print("wrote", out, names)


if __name__ == "__main__":
    main()
