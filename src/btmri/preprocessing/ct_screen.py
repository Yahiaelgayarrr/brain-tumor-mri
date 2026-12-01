"""P2.3c class-blind CT screen (D-019 amendment A10): round-1 verdicts, scores for all 6,000 images, round-2 gallery, largest-group montage.

``python -m btmri.preprocessing.ct_screen --config configs/splits.yaml``  (after ``make groups``; ``make ct-screen``)

Why class-blind: CT is an objective modality error, so the screen must not depend on the label. Every one of the 6,000 images
(all classes, train and test) gets (1) a *ring score* (share of bright >= 230 pixels in a band just inside the head outline: a CT
skull is a bright closed ring) and (2) the largest *centered tier-2 cosine* to any image already confirmed as CT (45 confirmed by
the Sub-Director in round 1 + the 4 known-CT c00260 images). Round-2 candidates are the not-yet-reviewed images that either score
cosine >= 0.60 or sit in the top-150 ring scores. NOTHING is excluded here: ``exclusions.csv`` changes only after the round-2 verdict.

Leakage (L1): test images are only embedded/scored (reading is allowed); the centering mean comes from the 4,994 official-train
non-excluded rows and no threshold or model is fitted on a test image.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from btmri.preprocessing import tier2 as t2  # noqa: E402
from btmri.preprocessing.ct_candidates import read_gray, ring_score, tail  # noqa: E402
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json  # noqa: E402

RUN_ID = "P2-AUD-002"
BLUE, RED, ORANGE = "#0072B2", "#D55E00", "#E69F00"


def load_reviews(cfg: dict, meta: pd.DataFrame) -> pd.DataFrame:
    """Read ALL rounds of ``configs/ct_review.yaml``; assert unique basenames that all exist in metadata."""
    rev = pd.DataFrame(yaml.safe_load(repo_path(cfg["ct_screen"]["review_file"]).read_text())["reviews"])
    assert rev["basename"].is_unique, "duplicate basename in ct_review.yaml"
    assert set(rev["basename"]) <= set(meta["basename"]), "ct_review.yaml basename missing from metadata"
    return rev


def load_round1(cfg: dict, meta: pd.DataFrame) -> pd.DataFrame:
    """Round-1 rows only (later rounds are appended to the same file); assert the expected verdict counts."""
    cs = cfg["ct_screen"]
    rev = load_reviews(cfg, meta)
    rev = rev[rev["round"] == 1].reset_index(drop=True)
    got = rev["verdict"].value_counts().to_dict()
    assert got == cs["r1_expected"], f"round-1 verdict counts {got} != {cs['r1_expected']}"
    return rev


def ct_table(meta: pd.DataFrame, rev: pd.DataFrame, exp: dict) -> dict:
    """Split/class table of the confirmed CT images; STOP (QUESTION) when it differs from the expectation."""
    m = meta.set_index("basename").loc[rev.loc[rev["verdict"] == "ct", "basename"]]
    tab = {f"{s}/{c}": int(v) for (s, c), v in m.groupby(["split", "class_code"]).size().items()}
    print("confirmed CT (45) split/class:", tab)
    if tab != exp:
        sys.exit(
            f"===== QUESTION =====\nTASK: P2.3c\nBLOCKER: class x split table of the 45 confirmed CT differs from the expected one\n"
            f"EVIDENCE: got {tab}, expected {exp}\n===================="
        )
    return tab


def scores(meta: pd.DataFrame, feats: np.ndarray, rev: pd.DataFrame, cfg: dict, n_confirmed: int = 49) -> pd.DataFrame:
    """ring score/rank, max centered cosine to the confirmed set (self excluded), nearest confirmed image, ranks, review status."""
    n = len(meta)
    rc = cfg["ct_candidates"]["ring"]
    ring = np.array(
        [ring_score(read_gray(p), rc["threshold"], rc["erode_px"], rc["bright"]) for p in meta["processed_path"]]
    )
    bn = meta["basename"].to_numpy()
    order = np.lexsort((bn, -ring))
    ring_rank = np.empty(n, int)
    ring_rank[order] = np.arange(1, n + 1)
    rows = t2.centering_index(meta)
    assert len(rows) == 4994
    E = t2.center_and_normalise(feats, t2.fit_mean(feats, rows))
    pos = {b: i for i, b in enumerate(bn)}
    conf = np.array([pos[b] for b in rev.loc[rev["verdict"].isin(["ct", "ref_excluded"]), "basename"]])
    assert len(conf) == n_confirmed
    cos = E @ E[conf].T
    cos[conf, np.arange(len(conf))] = -np.inf  # an image is not "similar to itself"
    mx, arg = cos.max(axis=1), cos.argmax(axis=1)
    cos_order = np.lexsort((bn, -mx))
    cos_rank = np.empty(n, int)
    cos_rank[cos_order] = np.arange(1, n + 1)
    df = pd.DataFrame(
        {
            "basename": bn,
            "split": meta["split"].to_numpy(),
            "class": meta["class_code"].to_numpy(),
            "plane": meta["plane_code"].to_numpy(),
            "ring": np.round(ring, 5),
            "ring_rank": ring_rank,
            "max_cos_confirmed": np.round(mx, 5),
            "nearest_confirmed": bn[conf][arg],
            "cos_rank": cos_rank,
            "is_excluded": meta["is_excluded"].to_numpy(),
            "processed_path": meta["processed_path"].to_numpy(),
        }
    )
    r = rev.set_index("basename")
    df["reviewed_round"] = df["basename"].map(r["round"]).astype("Int64")
    df["verdict"] = df["basename"].map(r["verdict"])
    return df


def round2(df: pd.DataFrame, c2: dict) -> pd.DataFrame:
    """Not-yet-reviewed images with cosine >= min_cos OR ring_rank <= max; sorted by cosine desc; records which rule caught each."""
    new = df[df["reviewed_round"].isna()]
    a, b = new["max_cos_confirmed"] >= c2["min_cos_confirmed"], new["ring_rank"] <= c2["ring_rank_max"]
    cand = new[a | b].copy()
    cand["caught_by"] = np.where(a[cand.index] & b[cand.index], "cos+ring", np.where(a[cand.index], "cos", "ring"))
    cand = cand.sort_values(["max_cos_confirmed", "basename"], ascending=[False, True]).reset_index(drop=True)
    cand["tile"] = [f"D{k:02d}" for k in range(1, len(cand) + 1)]
    return cand


RULE_NOTE_R2 = "Line under tile: centered tier-2 cosine to the nearest confirmed CT; rule = cos (≥ 0.60), ring (top-150 ring score) or both."


def draw_tiles(
    cand: pd.DataFrame, path, title: str, cols: int, dpi: int, note: str, rule_note: str = RULE_NOTE_R2
) -> None:
    """Numbered tile gallery of processed images; title = tail, class-plane, ring; caption line = cosine to nearest confirmed + rule."""
    rows = int(np.ceil(len(cand) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.75 * rows + 1.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), cand.iterrows()):
        ax.imshow(read_gray(r["processed_path"]), cmap="gray", vmin=0, vmax=255)
        col = RED if r["split"] == "test" else "black"
        ax.set_title(
            f"{r['tile']} {tail(r['basename'])}\n{r['class']}-{r['plane']}  ring {r['ring']:.2f}",
            fontsize=8.5,
            color=col,
            pad=2,
        )
        ax.text(
            0.5,
            -0.02,
            f"cos→confirmed {r['max_cos_confirmed']:.2f} [{r['caught_by']}]",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7,
        )
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    fig.text(
        0.5,
        0.004,
        note
        + "\nTitle: tile, file-name tail (red = official-test), class-plane, ring score (share of ≥230 pixels in a 12 px band inside the head outline). "
        + rule_note,
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.975), h_pad=1.2)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def draw_largest_groups(meta: pd.DataFrame, gids: list[str], path, dpi: int, cols: int = 10) -> dict:
    """One panel per ``split_group`` (all members incl. excluded/dropped bridges), processed thumbnails titled tail + class + plane."""
    members = {g: meta[meta["split_group"] == g].sort_values("index") for g in gids}
    heights = [int(np.ceil(len(m) / cols)) for m in members.values()]
    fig = plt.figure(figsize=(2.0 * cols, 2.5 * sum(heights) + 2.4))
    subs = fig.subfigures(len(gids), 1, height_ratios=heights)
    for sf, (g, m) in zip(np.atleast_1d(subs), members.items()):
        ax = sf.subplots(int(np.ceil(len(m) / cols)), cols, squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for a, (_, r) in zip(ax.ravel(), m.iterrows()):
            a.imshow(read_gray(r["processed_path"]), cmap="gray", vmin=0, vmax=255)
            flag = " (excl.)" if r["is_excluded"] else (" (dup)" if r["dedup_drop"] else "")
            a.set_title(f"{tail(r['basename'])}\n{r['class_code']}-{r['plane_code']}{flag}", fontsize=8, pad=2)
        cc = m["class_code"].value_counts().to_dict()
        sf.suptitle(
            f"{g}: {len(m)} images, classes {cc}, file indices {int(m['index'].min())}–{int(m['index'].max())}",
            fontsize=12,
            fontweight="bold",
        )
    fig.suptitle(
        "P2.3c the two largest split groups (official-train, NCC 0.93 ∪ tier-2 cosine 0.87): all members, processed 256² images",
        fontsize=14,
        fontweight="bold",
        y=0.998,
    )
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return {
        g: {
            "n_members": int(len(m)),
            "classes": m["class_code"].value_counts().to_dict(),
            "planes": m["plane_code"].value_counts().to_dict(),
            "basenames": m["basename"].tolist(),
        }
        for g, m in members.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    if (
        '"run_id": "P2-AUD-003"'
        in repo_path(
            cfg["paths"]["metrics_dir"],
        )
        .joinpath("p2_ct_candidates.json")
        .read_text()[:200]
    ):
        raise SystemExit(
            "p2_ct_candidates.json now belongs to P2-AUD-003 (ct_screen_r3); P2-AUD-002 is superseded, refusing to overwrite"
        )
    cs, dpi = cfg["ct_screen"], cfg["groups"]["fig_dpi"]
    t0 = time.time()
    excl = repo_path(cfg["paths"]["processed_dir"]) / "exclusions.csv"
    excl_hash0 = hashlib.sha256(excl.read_bytes()).hexdigest()
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    assert len(meta) == 6000 and meta["split_group_all"].notna().all()
    feats = np.load(repo_path(cfg["groups"]["tier2"]["feats_npy"]))
    rev = load_round1(cfg, meta)
    tab45 = ct_table(meta, rev, cs["r1_expected_ct_by_split_class"])
    df = scores(meta, feats, rev, cfg)
    df.drop(columns=["processed_path"]).to_parquet(repo_path(cs["scores_parquet"]), index=False)
    cand = round2(df, cs["round2"])
    per = cs["round2"]["tiles_per_figure"]
    fig_dir = repo_path(cfg["paths"]["figures_dir"])
    shown1, shown2 = cand.iloc[:per], cand.iloc[per : 2 * per]
    figs = ["reports/figures/p2_ct_candidates_r2.png"]
    n_tot = len(cand)
    draw_tiles(
        shown1,
        fig_dir / "p2_ct_candidates_r2.png",
        "P2.3c CT screen, round-2 candidates (evidence only, no exclusion): processed 256² images",
        cs["round2"]["tile_cols"],
        dpi,
        f"{n_tot} round-2 candidates in total; tiles D01–D{len(shown1):02d} (highest cosine to a confirmed CT first) shown here.",
    )
    if len(shown2):
        figs.append("reports/figures/p2_ct_candidates_r2b.png")
        draw_tiles(
            shown2,
            fig_dir / "p2_ct_candidates_r2b.png",
            "P2.3c CT screen, round-2 candidates, continued",
            cs["round2"]["tile_cols"],
            dpi,
            f"Tiles {shown2['tile'].iloc[0]}–{shown2['tile'].iloc[-1]} of {n_tot} candidates.",
        )
    unshown = max(0, n_tot - 2 * per)
    bins = {
        f"[{lo:.2f}, {min(hi, 1.0):.2f}{']' if hi > 1 else ')'}": int(
            ((cand["max_cos_confirmed"] >= lo) & (cand["max_cos_confirmed"] < hi)).sum()
        )
        for lo, hi in cs["stopping_bins"]
    }
    ring150 = df.loc[df["ring_rank"] == cs["round2"]["ring_rank_max"]].iloc[0]
    # montage of the two largest split groups
    sizes = meta.loc[
        ~meta["is_excluded"] & ~meta["dedup_drop"] & (meta["split"] == "train"), "split_group"
    ].value_counts()
    gids = list(sizes.index[:2])
    montage = draw_largest_groups(meta, gids, fig_dir / "p2_largest_groups.png", dpi)
    assert hashlib.sha256(excl.read_bytes()).hexdigest() == excl_hash0 and len(pd.read_csv(excl)) == 10, (
        "exclusions.csv changed"
    )
    cand_rows = cand.drop(columns=["processed_path"]).assign(
        figure=lambda d: np.where(
            d.index < per, "p2_ct_candidates_r2.png", np.where(d.index < 2 * per, "p2_ct_candidates_r2b.png", "")
        )
    )
    all_rows = df.drop(columns=["processed_path", "nearest_confirmed", "is_excluded"])
    metrics = {
        "summary": {
            "n_images": int(len(df)),
            "n_round1_reviewed": int(df["reviewed_round"].notna().sum()),
            "round1_verdicts": rev["verdict"].value_counts().to_dict(),
            "confirmed_ct_by_split_class": tab45,
            "n_confirmed_used_for_cosine": 49,
            "centering_rows": 4994,
            "round2_rule": f"not reviewed AND (max_cos_confirmed >= {cs['round2']['min_cos_confirmed']} OR ring_rank <= {cs['round2']['ring_rank_max']})",
            "n_round2_candidates": n_tot,
            "n_round2_shown": int(len(shown1) + len(shown2)),
            "n_round2_unshown": unshown,
            "round2_by_rule": cand["caught_by"].value_counts().to_dict(),
            "round2_by_split_class": {
                f"{s}/{c}": int(v) for (s, c), v in cand.groupby(["split", "class"]).size().items()
            },
            "stopping_rule_cos_bins": bins,
            "n_round2_cos_below_0.60_ring_only": int(
                (cand["max_cos_confirmed"] < cs["round2"]["min_cos_confirmed"]).sum()
            ),
            "ring_score_at_rank_150": float(ring150["ring"]),
            "ring_150_basename": ring150["basename"],
            "exclusions_csv_unchanged": True,
            "exclusions_rows": 10,
            "largest_groups_montage": montage,
        },
        "round2_candidates": cand_rows.to_dict("records"),
        "all_images": all_rows.to_dict("records"),
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_ct_candidates.json",
        run_id=RUN_ID,
        phase=2,
        task="AUD",
        cfg=cfg,
        split="official_train+official_test (read-only audit, class-blind)",
        artifacts=figs + ["reports/figures/p2_largest_groups.png", cs["scores_parquet"], cs["review_file"]],
        metrics=metrics,
    )
    print(
        f"done in {time.time() - t0:.0f}s | round-2 candidates {n_tot} (shown {len(shown1) + len(shown2)}, unshown {unshown}) | cos bins {bins} | ring@150 {ring150['ring']:.3f}"
    )
    print(
        "by rule:",
        cand["caught_by"].value_counts().to_dict(),
        "| by split/class:",
        metrics["summary"]["round2_by_split_class"],
    )


if __name__ == "__main__":
    main()
