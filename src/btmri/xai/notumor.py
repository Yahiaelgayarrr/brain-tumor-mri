"""Where do the maps of no-tumor images put their weight? (D-016; Phase 5 brief step 6; run P5-XAI-006)

``python -m btmri.xai.notumor --config configs/xai.yaml``   reads the saved internal-test maps and the saved P3 predictions only

Each image is cut into three regions that together cover every pixel:

* **zeroed background** = outside the head mask;
* **head-edge ring** = inside the head mask and closer than ``f * r_eq`` to its boundary;
* **head interior** = the rest of the head mask.

The head mask is the non-zero area of the processed image: it includes P2's unzeroed 10-px margin and the scalp and skull (there is
no skull stripping), so "interior" is not the same as brain tissue and the ring is not the same as the skull.

A region's *energy share* is its part of the map's total; its *area share* is what a uniform map over the whole image would put there.
No model is built or run.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import binomtest

from btmri.eval import gate
from btmri.eval.bootstrap import cluster_bootstrap, cluster_bootstrap_difference
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import METRICS, REPORTS
from btmri.xai import evaluate as ev_mod
from btmri.xai.gradcam import upsample

REGIONS = ("head_interior", "head_edge_ring", "zeroed_background")
REGION_NAMES = {
    "head_interior": "head interior",
    "head_edge_ring": "head-edge ring",
    "zeroed_background": "zeroed background",
}
OUTSIDE = "edge_plus_background"
MASK_NOTE = (
    "the head mask is the non-zero area of the processed image: it includes P2's unzeroed 10-px margin and the scalp/skull "
    "(no skull stripping)"
)
SHARE_KEYS = (*REGIONS, OUTSIDE)


def regions(head: np.ndarray, width_px: float) -> dict[str, np.ndarray]:
    """The three disjoint regions. The distance to the boundary counts the image border as outside the head (zero padding)."""
    distance = ndimage.distance_transform_edt(np.pad(head, 1))[1:-1, 1:-1]
    ring = head & (distance < width_px)
    return {"head_interior": head & ~ring, "head_edge_ring": ring, "zeroed_background": ~head}


def region_shares(up: np.ndarray, parts: dict[str, np.ndarray]) -> dict[str, float]:
    """Energy share and area share per region, and of ring + background. Energy shares are NaN for an all-zero map."""
    total = float(up.sum(dtype=np.float64))
    out = {}
    for name in REGIONS:
        out[f"energy__{name}"] = float(up[parts[name]].sum(dtype=np.float64)) / total if total > 0 else float("nan")
        out[f"area__{name}"] = float(parts[name].mean())
    for kind in ("energy", "area"):
        out[f"{kind}__{OUTSIDE}"] = out[f"{kind}__head_edge_ring"] + out[f"{kind}__zeroed_background"]
    return out


def _means(columns: list[str]):
    return lambda x: {c: float(x[c].mean()) for c in columns}


def block(d: pd.DataFrame, n_boot: int, seed: int, tumor: bool) -> dict:
    """Mean energy and area shares with cluster-bootstrap CIs. All-zero maps have no shares: counted and left out."""
    used = d[~d["all_zero"]]
    out = {
        "n_images": int(len(d)),
        "n_all_zero_left_out": int(d["all_zero"].sum()),
        "n": int(len(used)),
        "n_clusters": int(used["split_group"].nunique()),
        "mean_ring_width_px": float(d["ring_width_px"].mean()),
    }
    if not len(used):
        return out
    columns = [f"{kind}__{r}" for kind in ("energy", "area") for r in SHARE_KEYS]
    columns += ["energy__tumor_mask", "area__tumor_mask"] if tumor else []
    ci = cluster_bootstrap(_means(columns), used, "split_group", n_boot, seed)
    out["energy_share"] = {c.split("__")[1]: v for c, v in ci.items() if c.startswith("energy__")}
    out["area_share"] = {c.split("__")[1]: v for c, v in ci.items() if c.startswith("area__")}
    return out


def difference(no_tumor: pd.DataFrame, tumor: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """no-tumor minus tumor in the ring + background share (two separate samples, clusters drawn independently)."""
    columns = [f"energy__{OUTSIDE}", f"area__{OUTSIDE}"]
    ci = cluster_bootstrap_difference(
        _means(columns),
        no_tumor[~no_tumor["all_zero"]],
        "split_group",
        tumor[~tumor["all_zero"]],
        "split_group",
        n_boot,
        seed,
    )
    return {"energy_share": ci[columns[0]], "area_share": ci[columns[1]]}


def summarize(d: pd.DataFrame, n_boot: int, seed: int) -> dict:
    no, tu = d[d["class_code"] == "no"], d[d["class_code"] != "no"]
    return {
        "no_tumor": block(no, n_boot, seed, False),
        "tumor": block(tu, n_boot, seed, True),
        "no_tumor_per_plane": {
            name: block(no[no["plane_code"] == code], n_boot, seed, False) for code, name in ev_mod.PLANE_NAMES.items()
        },
        f"difference_no_tumor_minus_tumor_{OUTSIDE}": difference(no, tu, n_boot, seed),
    }


def attention_flag(primary: dict, above: float) -> dict:
    """Flag (not a stop): the primary no-tumor mean ring + background energy share is above ``above``."""
    share = primary["no_tumor"]["energy_share"][OUTSIDE]
    return {
        "flag": "no-tumor attention mostly outside the head interior",
        "raised": bool(share["point"] > above),
        "rule": f"primary row, primary ring: no-tumor mean (edge ring + background) energy share > {above}",
        "share": share,
        "area_share_for_reference": primary["no_tumor"]["area_share"][OUTSIDE],
    }


def image_table(low: np.ndarray, heads: list[dict], masks: list[np.ndarray | None], fraction: float) -> pd.DataFrame:
    rows = []
    for start in range(0, len(low), 64):
        for k, up in enumerate(upsample(low[start : start + 64])):
            head, gt = heads[start + k], masks[start + k]
            width = fraction * head["r_eq"]
            rec = region_shares(up, regions(head["brain"], width))
            total = float(up.sum(dtype=np.float64))
            rec.update(
                all_zero=not up.any(),
                ring_width_px=width,
                energy__tumor_mask=float(up[gt].sum(dtype=np.float64)) / total
                if gt is not None and total > 0
                else np.nan,
                area__tumor_mask=float(gt.mean()) if gt is not None else np.nan,
            )
            rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ specificity by plane, from saved predictions
def rate_by_group(d: pd.DataFrame, hit: str, n_boot: int, seed: int) -> dict:
    """k of n with the Wilson interval (images as independent) and the cluster-bootstrap interval (split groups)."""
    k, n = int(d[hit].sum()), int(len(d))
    if not n:
        return {"k": 0, "n": 0}
    w = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    boot = cluster_bootstrap(lambda x: float(x[hit].mean()), d, "split_group", n_boot, seed)
    return {
        "k": k,
        "n": n,
        "rate": k / n,
        "wilson95_lo": float(w.low),
        "wilson95_hi": float(w.high),
        "n_clusters": int(d["split_group"].nunique()),
        "cluster_bootstrap95": boot,
    }


def specificity_by_plane(pred: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """No-tumor specificity and tumor sensitivity by plane, under A15 (``pred_threshold``) and plain argmax."""
    out = {"source": "saved predictions only (no new pass)"}
    for rule, column in (("a15", "pred_threshold"), ("argmax", "pred_argmax")):
        d = pred.assign(said_no=(pred[column] == "no").astype(float), said_tumor=(pred[column] != "no").astype(float))
        out[rule] = {}
        for name, hit, sub in (
            ("no_tumor_specificity", "said_no", d[d["true_label"] == "no"]),
            ("tumor_sensitivity", "said_tumor", d[d["true_label"] != "no"]),
        ):
            out[rule][name] = {
                "overall": rate_by_group(sub, hit, n_boot, seed),
                **{
                    plane: rate_by_group(sub[sub["plane_code"] == code], hit, n_boot, seed)
                    for code, plane in ev_mod.PLANE_NAMES.items()
                },
            }
    return out


def load_predictions(cfg: dict, meta: pd.DataFrame) -> pd.DataFrame:
    """The saved P3 internal-test predictions with the metadata plane and split group of the mapped images."""
    path = REPORTS / "predictions" / f"{cfg['model_run']}_internal_test.parquet"
    pred = pd.read_parquet(path, columns=["image_id", "true_label", "pred_threshold", "pred_argmax"])
    info = meta[["basename", "class_code", "plane_code", "split_group"]].rename(columns={"basename": "image_id"})
    out = pred.merge(info, on="image_id", how="inner", validate="one_to_one")
    if len(out) != len(pred) or len(out) != len(meta) or (out["true_label"] != out["class_code"]).any():
        raise RuntimeError("saved predictions and mapped images disagree: stop and ask")
    if not set(out["pred_threshold"]) | set(out["pred_argmax"]) <= {"gl", "me", "pi", "no"}:
        raise RuntimeError("unexpected label in the saved predictions")
    return out


# ------------------------------------------------------------------ build
def evaluate(cfg: dict, split: str, inputs: dict) -> dict:
    ev = cfg["evaluation"]
    n_boot, seed = int(cfg["bootstrap"]["n_resamples"]), int(cfg["bootstrap"]["seed"])
    fractions = [float(f) for f in ev["ring_fraction"]]
    npz, meta = inputs["npz"], inputs["meta"]
    n_no = int((meta["class_code"] == "no").sum())
    if n_no != int(ev["expected_n_notumor"][split]) or len(meta) - n_no != int(ev["expected_n_tumor"][split]):
        raise RuntimeError(f"{split}: {n_no} no-tumor and {len(meta) - n_no} tumor images: stop and ask")
    heads = [ev_mod.head_geometry(ev_mod.read_grey(p)) for p in meta["processed_z_path"]]
    masks = [
        None if r.class_code == "no" else ev_mod.read_grey(r.mask_path) > ev_mod.MASK_THRESHOLD
        for r in meta.itertuples()
    ]

    rows = {}
    for name, field in ev_mod.ROWS.items():
        layer, precision = name.split("_")
        rows[name] = {
            "role": "primary" if name == ev_mod.PRIMARY else "secondary",
            "layer": layer,
            "precision": precision,
            **({"label": ev_mod.unstable_label(cfg)} if layer == "layer3" else {}),
            "ring": {},
        }
        for f in fractions:
            table = pd.concat(
                [
                    meta[["basename", "class_code", "plane_code", "split_group"]].reset_index(drop=True),
                    image_table(npz[field], heads, masks, f),
                ],
                axis=1,
            )
            rows[name]["ring"][f"{f:.2f}"] = summarize(table, n_boot, seed)

    primary = rows[ev_mod.PRIMARY]["ring"][f"{fractions[0]:.2f}"]
    return {
        "headline": {"row": ev_mod.PRIMARY, "ring_fraction": fractions[0], **primary},
        "flags": {"notumor_outside_interior": attention_flag(primary, float(ev["notumor_flag_above"]))},
        "set": split,
        "primary_row": ev_mod.PRIMARY,
        "primary_ring_fraction": fractions[0],
        "regions": {
            "head_interior": "head mask minus the edge ring",
            "head_edge_ring": "inside the head mask, distance to its boundary < f x r_eq (image border counts as boundary)",
            "zeroed_background": "outside the head mask",
            "note": MASK_NOTE,
        },
        "definitions": {
            "energy_share": "sum(up over region) / sum(up), mean over images; all-zero maps left out",
            "area_share": "region pixels / 65536, mean over the same images",
        },
        "bootstrap": {"n_resamples": n_boot, "seed": seed, "level": 0.95, "cluster_col": "split_group"},
        "input_check": inputs["check"],
        "specificity_by_plane": specificity_by_plane(load_predictions(cfg, meta), n_boot, seed)
        if split == "internal_test"
        else None,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/xai.yaml")
    cfg = load_config(repo_path(ap.parse_args(argv).config))
    split = "internal_test"
    with ev_mod.no_model():
        inputs = ev_mod.load_inputs(cfg, split)
        metrics = evaluate(cfg, split, inputs)
    out = METRICS / "p5_notumor_attention.json"
    write_metrics_json(
        out,
        run_id=cfg["evaluation"]["notumor_run_id"],
        phase=5,
        task="XAI",
        cfg=cfg,
        metrics=metrics,
        artifacts=[f"reports/metrics/{out.name}", metrics["input_check"]["npz"]],
        split=gate.SPLIT_LABELS[split],
    )
    head = json.loads(out.read_text())["metrics"]["headline"]
    for group in ("no_tumor", "tumor"):
        shares = {r: round(v["point"], 4) for r, v in head[group]["energy_share"].items()}
        print(group, "n", head[group]["n"], "energy", shares)
    print(metrics["flags"]["notumor_outside_interior"])


if __name__ == "__main__":
    main()
