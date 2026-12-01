"""P1.2 type checks and file-property shortcut check (run P1-AUD-004).
``python -m btmri.audit.type_checks`` -> reports/metrics/p1_type_checks.json

Why (rubric step 1, "detect type mismatches"): colour mode, format vs extension, labels, mask validity -- plus the
question that matters for a defensible result: do non-anatomical file properties (image size, colour mode, JPEG tables)
already separate the classes? If yes, a CNN can "cheat" on them. A red flag is REPORTED, not fixed (P2 decides).
Cramér's V is reported plain (as the Brief asks) AND bias-corrected, because plain V is inflated for sparse tables
with many distinct values (e.g. ~200 distinct widths over 4 classes).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

from btmri.data.labels import CLASS_CODES, FOLDER_TO_CODE, PLANE_CODES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-AUD-004"
CAT_VARS = ["width", "height", "size_pair", "pil_mode", "n_channels", "pil_format", "jpeg_qt_hash", "jpeg_subsampling"]
SIZE_VARS = ["width", "height", "size_pair"]
NUM_VARS = ["file_bytes", "jpeg_qt_luma_mean"]
TOP_K = 12
V_FLAG = 0.3
OVERLAP_FLAG = 0.5


def cramers_v(table: pd.DataFrame) -> dict:
    """Plain and Bergsma bias-corrected Cramér's V of a variable-by-class contingency table.

    Plain V = sqrt(chi2 / (n * (min(r, k) - 1))). Bergsma (2013) subtracts the expected chi2 under independence
    ((r-1)(k-1)/(n-1)) and shrinks r, k, so sparse tables (many distinct widths, few images each) do not look
    associated by chance. Degenerate tables (one row or column) give 0.
    """
    t = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    r, k = t.shape
    if r < 2 or k < 2:
        return {"v": 0.0, "v_bias_corrected": 0.0}
    n = float(t.values.sum())
    chi2 = float(chi2_contingency(t.values, correction=False)[0])
    phi2 = chi2 / n
    v = float(np.sqrt(phi2 / (min(r, k) - 1)))
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    vc = float(np.sqrt(phi2c / max(min(kc - 1, rc - 1), 1e-12)))
    return {"v": v, "v_bias_corrected": vc}


def overlap_no_vs_tumor(sub: pd.DataFrame, var: str) -> float:
    """Histogram intersection sum_k min(p_no(k), p_tumor(k)) between no-tumor and pooled tumor images (1 = same)."""
    p_no = sub.loc[sub["class_code"] == "no", var].value_counts(normalize=True)
    p_tu = sub.loc[sub["class_code"] != "no", var].value_counts(normalize=True)
    idx = p_no.index.union(p_tu.index)
    return float(np.minimum(p_no.reindex(idx, fill_value=0), p_tu.reindex(idx, fill_value=0)).sum())


def crosstab_top(sub: pd.DataFrame, var: str) -> dict:
    """Contingency counts category x class, keeping the TOP_K most frequent categories (rest pooled as __other__)."""
    ct = pd.crosstab(sub[var].astype(str), sub["class_code"]).reindex(columns=list(CLASS_CODES), fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    if len(ct) > TOP_K:
        other = ct.iloc[TOP_K:].sum()
        ct = pd.concat([ct.iloc[:TOP_K], pd.DataFrame([other], index=["__other__"])])
    return {k: {c: int(v) for c, v in row.items()} for k, row in ct.iterrows()}


def shortcut_check(df: pd.DataFrame) -> dict:
    """Crosstabs, Cramér's V, overlap and Kruskal-Wallis for file properties vs class, train and test separately."""
    df = df.assign(size_pair=df["width"].astype(str) + "x" + df["height"].astype(str))
    out: dict = {"categorical": {}, "numeric": {}}
    for var in CAT_VARS:
        out["categorical"][var] = {}
        for s in ("train", "test"):
            sub = df[df["split"] == s]
            full = pd.crosstab(sub[var].astype(str), sub["class_code"])
            out["categorical"][var][s] = {
                "n_distinct": int(sub[var].astype(str).nunique()),
                **cramers_v(full),
                "overlap_no_tumor_vs_tumor": overlap_no_vs_tumor(sub.assign(**{var: sub[var].astype(str)}), var),
                "crosstab_top": crosstab_top(sub, var),
            }
    for var in NUM_VARS:
        out["numeric"][var] = {}
        for s in ("train", "test"):
            sub = df[df["split"] == s]
            per = {c: sub.loc[sub["class_code"] == c, var].astype(float) for c in CLASS_CODES}
            out["numeric"][var][s] = {
                "per_class": {
                    c: {
                        "median": float(v.median()),
                        "q1": float(v.quantile(0.25)),
                        "q3": float(v.quantile(0.75)),
                        "iqr": float(v.quantile(0.75) - v.quantile(0.25)),
                    }
                    for c, v in per.items()
                },
                "kruskal_wallis_p": float(kruskal(*per.values()).pvalue),
            }
    cat = out["categorical"]
    flags = {"v_ge_0.3": [], "v_bias_corrected_ge_0.3": [], "overlap_lt_0.5": []}
    for var in SIZE_VARS:
        for s in ("train", "test"):
            r = cat[var][s]
            if r["v"] >= V_FLAG:
                flags["v_ge_0.3"].append(f"{var}/{s} V={r['v']:.3f}")
            if r["v_bias_corrected"] >= V_FLAG:
                flags["v_bias_corrected_ge_0.3"].append(f"{var}/{s} V_corr={r['v_bias_corrected']:.3f}")
    for s in ("train", "test"):
        r = cat["size_pair"][s]["overlap_no_tumor_vs_tumor"]
        if r < OVERLAP_FLAG:
            flags["overlap_lt_0.5"].append(f"size_pair/{s} overlap={r:.3f}")
    out["size_differs_by_class"] = bool(flags["v_ge_0.3"] or flags["overlap_lt_0.5"])
    out["size_differs_by_class_bias_corrected_V_only"] = bool(
        flags["v_bias_corrected_ge_0.3"] or flags["overlap_lt_0.5"]
    )
    out["flag_details"] = flags
    out["flag_rule"] = (
        f"size_differs_by_class = any size variable (width, height, width x height) with Cramér's V >= {V_FLAG} "
        f"(plain, per split) OR no-tumor vs tumor size-pair overlap < {OVERLAP_FLAG} in any split"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    df = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    gray3 = df[(df["n_channels"] == 3) & df["rgb_identical"]]
    rgb_diff = df[(df["n_channels"] == 3) & ~df["rgb_identical"]]
    masks = df[df["has_mask"]]
    nonbin = masks[masks["mask_is_binary_raw"] == False]  # noqa: E712
    size_mm = masks[masks["mask_size_matches_image"] == False]  # noqa: E712
    fmt_mm = df[~df["format_matches_ext"]]
    folder_mm = df[df["folder_label"].map(FOLDER_TO_CODE) != df["class_code"]]
    bad_plane = df[~df["plane_code"].isin(PLANE_CODES)]
    sc = shortcut_check(df)
    metrics = {
        "colour_mode_by_split_class": {
            f"{s}/{c}/{m}": int(n) for (s, c, m), n in df.groupby(["split", "class_code", "pil_mode"]).size().items()
        },
        "n_channels_by_split_class": {
            f"{s}/{c}/{m}": int(n) for (s, c, m), n in df.groupby(["split", "class_code", "n_channels"]).size().items()
        },
        "rgb_stored_grayscale": {"n": len(gray3), "of_rgb_images": int((df["n_channels"] == 3).sum())},
        "rgb_non_identical": {
            "n": len(rgb_diff),
            "examples": [
                {"rel_path": r.rel_path, "rgb_max_channel_diff": int(r.rgb_max_channel_diff)}
                for r in rgb_diff.head(20).itertuples()
            ],
        },
        "rgb_max_channel_diff_max": int(df["rgb_max_channel_diff"].max()),
        "format_vs_extension_mismatch": {"n": len(fmt_mm), "paths": fmt_mm["rel_path"].head(20).tolist()},
        "folder_vs_filename_class_mismatch": {"n": len(folder_mm), "paths": folder_mm["rel_path"].head(20).tolist()},
        "invalid_plane_codes": {"n": len(bad_plane), "paths": bad_plane["rel_path"].head(20).tolist()},
        "mask_size_mismatch": {"n": len(size_mm), "paths": size_mm["mask_rel_path"].head(20).tolist()},
        "mask_non_binary_raw": {
            "n": len(nonbin),
            "of_masks": len(masks),
            "examples": [
                {
                    "mask": r.mask_rel_path,
                    "n_unique": int(r.mask_n_unique_raw),
                    "nonbinary_px_frac": float(r.mask_nonbinary_px_frac),
                }
                for r in nonbin.head(20).itertuples()
            ],
            "n_unique_min_max": [int(masks["mask_n_unique_raw"].min()), int(masks["mask_n_unique_raw"].max())],
            "nonbinary_px_frac_max": float(masks["mask_nonbinary_px_frac"].max()),
            "n_masks_with_ambiguous_px": int((masks["mask_ambiguous_px"] > 0).sum()),
            "ambiguous_band": cfg["metadata"]["mask_ambiguous_band"],
            "interpretation": "non-binary raw values are PNG edge ringing near 0/255; no pixel falls in the ambiguous band, so binarising at 127 is stable"
            if int((masks["mask_ambiguous_px"] > 0).sum()) == 0
            else "some masks have pixels in the ambiguous band: review",
        },
        "mask_empty": {"n": int(masks["mask_empty"].sum())},
        "mask_multi_component": {
            "n_masks_with_more_than_1_component": int((masks["mask_n_components"] > 1).sum()),
            "max_components": int(masks["mask_n_components"].max()),
        },
        "no_tumor_images_with_mask": int(df[(df["class_code"] == "no") & df["has_mask"]].shape[0]),
        "tumor_images_without_mask": int(df[(df["class_code"] != "no") & ~df["has_mask"]].shape[0]),
        "shortcut_check": sc,
        "red_flags": ([f"FILE-SIZE SHORTCUT RISK: {sc['flag_details']}"] if sc["size_differs_by_class"] else [])
        + [
            f"FILE-PROPERTY SHORTCUT RISK: {v} Cramér's V train={sc['categorical'][v]['train']['v']:.3f}, "
            f"test={sc['categorical'][v]['test']['v']:.3f}; no-tumor vs tumor overlap train="
            f"{sc['categorical'][v]['train']['overlap_no_tumor_vs_tumor']:.3f}, test="
            f"{sc['categorical'][v]['test']['overlap_no_tumor_vs_tumor']:.3f}"
            for v in ("pil_mode", "jpeg_qt_hash", "jpeg_subsampling")
            if max(sc["categorical"][v][s]["v"] for s in ("train", "test")) >= V_FLAG
        ],
    }
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p1_type_checks.json"
    write_metrics_json(
        out, run_id=RUN_ID, phase=1, task="AUD", cfg=cfg, metrics=metrics, artifacts=[cfg["metadata"]["parquet"]]
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
