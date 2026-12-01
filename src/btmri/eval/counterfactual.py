"""A12 resolution counterfactual on a trained CNN (inference only): "would this tumor image still be called a tumor if it had been
acquired at the low resolution typical of the no-tumor source?"

The images come from the P2 raw-space implementation (``btmri.data.counterfactual``): A1 shrinks the original crop to the no-tumor
dev median side (from configs/preprocess.yaml) and resizes back; A2 adds a JPEG q90 round trip. Images whose crop is already at or
below that side are unchanged ("identity") and carry no information, so the primary numbers are over the non-identity images.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from btmri.data.counterfactual import resolution_counterfactual_from_raw
from btmri.data.datasets import _check_rows
from btmri.data.transforms import build_transform
from btmri.eval.bootstrap import cluster_bootstrap
from btmri.utils.metrics_io import load_config, repo_path

PREPROCESS_CONFIG = "configs/preprocess.yaml"


def settings(pre_cfg: dict | None = None) -> tuple[int, dict[str, int | None]]:
    """(target side, {variant: jpeg_quality}) from the resolution_reference block written in P2."""
    pre_cfg = load_config(PREPROCESS_CONFIG) if pre_cfg is None else pre_cfg
    cf = pre_cfg["data"]["resolution_reference"]["counterfactual"]
    return int(cf["target_side"]), {name: v["jpeg_quality"] for name, v in cf["variants"].items()}


class CounterfactualDataset(Dataset):
    """(val-transformed counterfactual image, identity flag, basename) for the given rows; the same L1/L5 guard as the loaders."""

    def __init__(
        self,
        basenames: Sequence[str],
        target_side: int,
        jpeg_quality: int | None,
        final: bool = False,
        pre_cfg: dict | None = None,
    ):
        _check_rows(pd.DataFrame({"basename": list(basenames)}), final)
        self.cfg = load_config(PREPROCESS_CONFIG) if pre_cfg is None else pre_cfg
        meta = pd.read_parquet(repo_path(self.cfg["paths"]["metadata_parquet"]))
        meta = meta[meta["basename"].isin(set(basenames))].set_index("basename", drop=False).loc[list(basenames)]
        self.rows = meta.to_dict("records")
        self.target_side, self.jpeg_quality = target_side, jpeg_quality
        self.transform = build_transform(self.cfg, train=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        cf = resolution_counterfactual_from_raw(row, self.target_side, self.jpeg_quality, self.cfg)
        rgb = np.repeat(cf.image[:, :, None], 3, axis=2)
        return self.transform(image=rgb)["image"], torch.tensor(cf.identity), row["basename"]


def _stats(d: pd.DataFrame) -> dict[str, float]:
    """flip rate = share of images called tumor on the original that are called "no" on the counterfactual."""
    tumor_orig = ~d["orig_is_no"].to_numpy(bool)
    n_tumor = int(tumor_orig.sum())
    flips = int((tumor_orig & d["cf_is_no"].to_numpy(bool)).sum())
    return {
        "flip_rate": flips / n_tumor if n_tumor else float("nan"),
        "delta_p_no": float(np.mean(d["p_no_cf"].to_numpy() - d["p_no_orig"].to_numpy())) if len(d) else float("nan"),
    }


def _block(d: pd.DataFrame, cluster_col: str, n_boot: int, seed: int) -> dict:
    if not len(d):
        return {"n": 0}
    ci = cluster_bootstrap(_stats, d, cluster_col, n_boot, seed)
    return {
        "n": int(len(d)),
        "n_predicted_tumor_original": int((~d["orig_is_no"]).sum()),
        "mean_p_no_original": float(d["p_no_orig"].mean()),
        "mean_p_no_counterfactual": float(d["p_no_cf"].mean()),
        "pred_no_share_original": float(d["orig_is_no"].mean()),
        "pred_no_share_counterfactual": float(d["cf_is_no"].mean()),
        "flip_rate": ci["flip_rate"],
        "delta_p_no": ci["delta_p_no"],
    }


def summarize(d: pd.DataFrame, cluster_col: str, n_boot: int = 1000, seed: int = 42) -> dict:
    """``d``: one row per TUMOR image with class_code, identity, orig_is_no, cf_is_no, p_no_orig, p_no_cf and ``cluster_col``.

    With a ``scale_bin`` column (original-resolution bin), each block also gets ``per_scale_bin``: the resolution shortcut should
    show most where the original resolution was highest.
    """
    out = {"n_tumor": int(len(d)), "n_identity": int(d["identity"].sum())}
    for name, sub in (("non_identity", d[~d["identity"]]), ("all", d)):
        out[name] = {
            "overall": _block(sub, cluster_col, n_boot, seed),
            "per_class": {
                c: _block(sub[sub["class_code"] == c], cluster_col, n_boot, seed)
                for c in sorted(d["class_code"].unique())
            },
        }
        if "scale_bin" in d:
            out[name]["per_scale_bin"] = {
                str(b): _block(sub[sub["scale_bin"] == b], cluster_col, n_boot, seed)
                for b in sorted(d["scale_bin"].unique())
            }
    return out
