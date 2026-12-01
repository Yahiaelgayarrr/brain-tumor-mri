"""P2.3b CT-candidate gallery: EVIDENCE for the pending Director decision on CT-like images (D-019 item 1). Nothing is excluded here.

``python -m btmri.preprocessing.ct_candidates --config configs/splits.yaml``  (after ``split_groups``; ``make ct-candidates``)

Why: c00260 (4 images) was judged CT, not MRI. The Sub-Director found 15 official-train no-tumor axial images that look similar,
so the Director needs the full list of look-alikes before deciding on exclusions. Three independent rules, so that one
rule's blind spot does not hide an image:

* (a) **tier-2 neighbours**: centered ResNet50 cosine >= 0.80 to any seed (a CNN notices texture/contrast that NCC does not);
* (b) **group mates**: members of the seeds' ``split_group_all`` (NCC/tier-1 neighbours, train or test);
* (c) **bright-bone ring**: in a CT slice the skull is the brightest structure and forms a closed bright ring around the brain,
  whereas T1 scalp fat is not a closed bright ring. Score = share of ring pixels >= 230, ring = brain mask minus the mask
  eroded by 12 px, brain mask = threshold 20 + largest contour (same recipe as D-004 uses for the crop).

Leakage (L1): reading test images is allowed for an audit; nothing here is fitted on them. The centering mean comes from the
4,994 official-train non-excluded rows only (``tier2.centering_index``), exactly as in the split-grouping.
"""

from __future__ import annotations

import argparse
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from btmri.preprocessing import tier2 as t2  # noqa: E402
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json  # noqa: E402

RUN_ID = "P2-AUD-001"
BLUE, RED = "#0072B2", "#D55E00"


# ------------------------------------------------------------------------------------------------ rule (c)
def ring_score(img: np.ndarray, threshold: int = 20, erode_px: int = 12, bright: int = 230) -> float:
    """Share of pixels >= ``bright`` in an ``erode_px``-wide band just inside the outline of the brain/head mask.

    Mask = largest external contour of ``img > threshold``, filled. The band = mask minus the mask eroded with a disc of
    radius ``erode_px``. The mask is zero-padded before eroding, so a head that touches the image border still has its ring
    counted there (cv2's default border would silently skip it). Returns 0.0 when nothing is above the threshold.
    A CT skull (very bright, closed) scores near 1; a T1 head (bright scalp fat is thin and open, brain is mid-grey) scores low.
    """
    cs, _ = cv2.findContours((img > threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    mask = np.zeros(img.shape, np.uint8)
    cv2.drawContours(mask, [max(cs, key=cv2.contourArea)], -1, 1, thickness=-1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    pad = erode_px + 1
    eroded = cv2.erode(np.pad(mask, pad), k)[pad:-pad, pad:-pad]
    band = (mask > 0) & (eroded == 0)
    return float((img[band] >= bright).mean()) if band.any() else 0.0


def read_gray(path: str) -> np.ndarray:
    g = cv2.imread(str(repo_path(path)), cv2.IMREAD_GRAYSCALE)
    assert g is not None, path
    return g


# ------------------------------------------------------------------------------------------------ candidates
def select(meta: pd.DataFrame, feats: np.ndarray, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Union of rules (a), (b), (c) plus seeds and REF; one row per image with the evidence that caught it."""
    c = cfg["ct_candidates"]
    n = len(meta)
    seeds = np.flatnonzero(
        (
            (meta["split"] == "train")
            & (meta["class_code"] == "no")
            & (meta["plane_code"] == "ax")
            & meta["index"].isin(c["seed_file_indices"])
        ).to_numpy()
    )
    assert len(seeds) == len(c["seed_file_indices"]), "a seed index is not an official-train no-tumor axial image"
    refs = np.flatnonzero((meta["exclusion_reason"] == c["reference_reason"]).to_numpy())
    assert len(refs) == 4, f"expected the 4 c00260 images, got {len(refs)}"
    rows = t2.centering_index(meta)
    assert len(rows) == 4994
    E = t2.center_and_normalise(feats, t2.fit_mean(feats, rows))
    cos_seed = E @ E[seeds].T  # (6000, n_seeds)
    cos_seed[seeds, np.arange(len(seeds))] = -np.inf  # a seed is not "similar to itself"
    max_cos_seed, nearest = cos_seed.max(axis=1), cos_seed.argmax(axis=1)
    max_cos_ref = (E @ E[refs].T).max(axis=1)
    rule_a = max_cos_seed >= c["cosine_to_seed"]
    groups = set(meta["split_group_all"].iloc[seeds])
    rule_b = meta["split_group_all"].isin(groups).to_numpy()
    rc = c["ring"]
    ring = np.array(
        [ring_score(read_gray(p), rc["threshold"], rc["erode_px"], rc["bright"]) for p in meta["processed_path"]]
    )
    order = np.lexsort((meta["basename"].to_numpy(), -ring))  # score desc, ties by basename (deterministic)
    ring_rank = np.empty(n, int)
    ring_rank[order] = np.arange(1, n + 1)
    rule_c = ring_rank <= rc["top_n"]
    is_seed, is_ref = np.zeros(n, bool), np.zeros(n, bool)
    is_seed[seeds], is_ref[refs] = True, True
    keep = rule_a | rule_b | rule_c | is_seed | is_ref
    df = pd.DataFrame({"idx": np.flatnonzero(keep)})
    i = df["idx"].to_numpy()
    df["basename"], df["split"] = meta["basename"].to_numpy()[i], meta["split"].to_numpy()[i]
    df["class"], df["plane"] = meta["class_code"].to_numpy()[i], meta["plane_code"].to_numpy()[i]
    df["file_index"] = meta["index"].to_numpy()[i]
    df["is_excluded"] = meta["is_excluded"].to_numpy()[i]
    df["split_group_all"] = meta["split_group_all"].to_numpy()[i]
    df["processed_path"] = meta["processed_path"].to_numpy()[i]
    df["seed"], df["ref"] = is_seed[i], is_ref[i]
    df["rule_a_cosine"], df["rule_b_group"], df["rule_c_ring"] = rule_a[i], rule_b[i], rule_c[i]
    df["rules"] = [
        ",".join(r for r, f in (("seed", s), ("ref", rf), ("a", a), ("b", b), ("c", cc)) if f)
        for s, rf, a, b, cc in zip(df["seed"], df["ref"], df["rule_a_cosine"], df["rule_b_group"], df["rule_c_ring"])
    ]
    df["max_cos_to_seed"] = np.round(max_cos_seed[i], 5)
    df["nearest_seed"] = meta["basename"].to_numpy()[seeds][nearest[i]]
    df["max_cos_to_ref"] = np.round(max_cos_ref[i], 5)
    df["ring_score"] = np.round(ring[i], 5)
    df["ring_rank_of_6000"] = ring_rank[i]
    # display priority = max(cosine to a seed, ring-rank score), ring-rank score = 1 - (rank - 1)/6000 (rank 1 -> 1.0)
    df["priority"] = np.maximum(df["max_cos_to_seed"], 1.0 - (df["ring_rank_of_6000"] - 1) / n).round(5)
    info = {
        "n_seeds": int(len(seeds)),
        "n_refs": int(len(refs)),
        "n_rule_a": int(rule_a.sum()),
        "n_rule_b": int(rule_b.sum()),
        "n_rule_c": int(rule_c.sum()),
        "seed_split_group_all_ids": sorted(groups),
        "centering_rows": int(len(rows)),
        "ring_score_of_seeds_mean": float(ring[seeds].mean()),
        "ring_score_of_refs_mean": float(ring[refs].mean()),
        "ring_score_of_all_6000_median": float(np.median(ring)),
        "ring_score_rank40_value": float(ring[order[rc["top_n"] - 1]]),
    }
    return df.reset_index(drop=True), info


def order_for_display(df: pd.DataFrame, max_tiles: int) -> pd.DataFrame:
    """Tile order: seeds (by file index), then REF, then the other candidates by priority; when there are more than ``max_tiles``,
    seeds and REF are always shown (they carry the marks S / REF) and the remaining slots go to the highest priorities."""
    seeds = df[df["seed"]].sort_values("file_index")
    refs = df[df["ref"] & ~df["seed"]].sort_values("basename")
    rest = df[~df["seed"] & ~df["ref"]].sort_values(["priority", "basename"], ascending=[False, True])
    out = pd.concat([seeds, refs, rest]).reset_index(drop=True)
    out["tile"] = [f"C{k:02d}" if k <= max_tiles else "" for k in range(1, len(out) + 1)]
    out["shown"] = out["tile"] != ""
    return out


# ------------------------------------------------------------------------------------------------ figure
def tail(basename: str) -> str:
    """'brisc2025_train_02560_no_ax_t1.jpg' -> 'train_02560'."""
    p = basename.split("_")
    return f"{p[1]}_{p[2]}"


def draw(df: pd.DataFrame, cols: int, n_total: int, path, dpi: int) -> None:
    shown = df[df["shown"]]
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.75 * rows + 1.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), shown.iterrows()):
        ax.imshow(read_gray(r["processed_path"]), cmap="gray", vmin=0, vmax=255)
        mark = "S" if r["seed"] else ("REF" if r["ref"] else "")
        col = BLUE if r["seed"] else (RED if r["ref"] else "black")
        ax.set_title(
            f"{r['tile']} {mark}  {tail(r['basename'])}\n{r['class']}-{r['plane']}  ring {r['ring_score']:.2f}",
            fontsize=8.5,
            color=col,
            pad=2,
        )
        ax.text(
            0.5,
            -0.02,
            f"cos→seed {r['max_cos_to_seed']:.2f}  [{r['rules']}]",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=6.8,
        )
    note = (
        f"{n_total} candidates in total; all {len(shown)} shown."
        if len(shown) == n_total
        else f"{n_total} candidates in total; showing {len(shown)}: all seeds (S) and references (REF), then the highest max(cosine→seed, ring-rank score)."
    )
    fig.suptitle(
        "P2.3b CT-candidate gallery (evidence only, no exclusion): processed 256² images",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.004,
        note
        + "  S = seed (official-train no-tumor axial), REF = c00260 known CT.\nTitle: tile, tail of file name, class-plane, ring score "
        "(share of bright ≥230 pixels in a 12 px band inside the head outline). Rules: a = tier-2 cosine ≥ 0.80 to a seed, b = seed's split_group_all, c = top-40 ring score.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.975), h_pad=1.2)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def counts(df: pd.DataFrame, mask) -> dict:
    """Candidate counts per 'split/class' for the rows selected by ``mask``."""
    return {f"{s}/{k}": int(v) for (s, k), v in df[mask].groupby(["split", "class"]).size().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    c = cfg["ct_candidates"]
    t0 = time.time()
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p2_ct_candidates.json"
    if out.exists() and '"run_id": "P2-AUD-002"' in out.read_text()[:200]:
        raise SystemExit(
            "p2_ct_candidates.json now belongs to P2-AUD-002 (btmri.preprocessing.ct_screen); P2.3b is superseded, refusing to overwrite"
        )
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    assert len(meta) == 6000 and meta["split_group_all"].notna().all(), "run `make groups` first"
    feats = np.load(repo_path(cfg["groups"]["tier2"]["feats_npy"]))
    df, info = select(meta, feats, cfg)
    df = order_for_display(df, c["max_tiles"])
    draw(
        df,
        c["tile_cols"],
        len(df),
        repo_path(cfg["paths"]["figures_dir"]) / "p2_ct_candidates.png",
        cfg["groups"]["fig_dpi"],
    )
    plain = ~df["seed"] & ~df["ref"]
    metrics = {
        "n_candidates": int(len(df)),
        "n_shown": int(df["shown"].sum()),
        "max_tiles": c["max_tiles"],
        "display_note": (
            "all candidates shown"
            if df["shown"].all()
            else f"{int((~df['shown']).sum())} candidates are in this JSON but not in the figure: seeds and REF always shown, remaining slots by "
            "priority = max(max_cos_to_seed, 1 - (ring_rank_of_6000 - 1)/6000)"
        ),
        "rules": {
            "a": f"centered tier-2 cosine >= {c['cosine_to_seed']} to any seed (a seed's own cosine excluded)",
            "b": "member of a seed's split_group_all",
            "c": f"top {c['ring']['top_n']} of 6,000 by ring score",
            "seed": "official-train no-tumor axial seed",
            "ref": "c00260 known-CT reference (exclusions.csv non_mri_ct)",
        },
        "ring_definition": c["ring"]
        | {
            "mask": "largest external contour of img > threshold, filled",
            "ring": "mask minus mask eroded by an ellipse of radius erode_px (zero padded)",
            "score": "share of ring pixels >= bright",
        },
        "summary": info,
        "counts_by_split_class_all": counts(df, slice(None)),
        "counts_by_split_class_excluding_seeds_and_refs": counts(df, plain),
        "counts_by_rule": {r: int(df[f"rule_{r}"].sum()) for r in ("a_cosine", "b_group", "c_ring")}
        | {"seed": int(df["seed"].sum()), "ref": int(df["ref"].sum())},
        "counts_by_rule_combination": {k: int(v) for k, v in df["rules"].value_counts().items()},
        "n_test_images_among_candidates_excluding_refs": int(((df["split"] == "test") & ~df["ref"]).sum()),
        "no_exclusion_made": True,
        "candidates": [
            {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
            for _, r in df.drop(columns=["idx"]).iterrows()
        ],
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_ct_candidates.json",
        run_id=RUN_ID,
        phase=2,
        task="AUD",
        cfg=cfg,
        split="official_train+official_test (read-only audit)",
        artifacts=[
            "reports/figures/p2_ct_candidates.png",
            "data/processed/metadata.parquet",
            cfg["groups"]["tier2"]["feats_npy"],
        ],
        metrics=metrics,
    )
    print(
        f"done in {time.time() - t0:.0f}s | candidates {len(df)} (shown {int(df['shown'].sum())}) | rules a/b/c = {info['n_rule_a']}/{info['n_rule_b']}/{info['n_rule_c']} "
        f"| ring mean seeds {info['ring_score_of_seeds_mean']:.3f} refs {info['ring_score_of_refs_mean']:.3f} median {info['ring_score_of_all_6000_median']:.3f}"
    )


if __name__ == "__main__":
    main()
