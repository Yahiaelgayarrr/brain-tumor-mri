"""P2.3d class-blind CT screen, round 3 (D-019 A10): round-2 verdicts in, cosine to ALL confirmed CT recomputed, round-3 gallery.

``python -m btmri.preprocessing.ct_screen_r3 --config configs/splits.yaml``  (after ``make ct-screen``; ``make ct-screen-r3``)

Why again: each round's confirmed images are new anchors for the cosine score, so a CT series found in round 2 can pull in
look-alikes that round 1's anchors did not reach. Confirmed set = every ``ct`` verdict (rounds 1-2: 45 + 18 = 63) + the 4 known-CT
c00260 images = 67. Round-3 candidates = not reviewed AND max centered cosine to the confirmed set >= 0.40, all classes, train and test.
EVIDENCE ONLY: the A10 5% stop fired (train no-tumor CT 56 > 53), a Director escalation is pending, ``exclusions.csv`` is untouched.

Leakage (L1): test images are only embedded/scored; the centering mean comes from the 4,994 official-train non-excluded rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from btmri.preprocessing import ct_screen as cs_
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P2-AUD-003"
RULE_NOTE_R3 = "Line under tile: centered tier-2 cosine to the nearest of the 67 confirmed CT (round 3 rule: not reviewed and cosine ≥ 0.40)."


def split_class_table(meta: pd.DataFrame, names: list[str]) -> dict:
    m = meta.set_index("basename").loc[names]
    return {f"{s}/{c}": int(v) for (s, c), v in m.groupby(["split", "class_code"]).size().items()}


def index_ranges(meta: pd.DataFrame, names: list[str]) -> dict:
    """Filename-index min/max and the sorted list per split (transparency only, never used for selection)."""
    m = meta.set_index("basename").loc[names]
    return {
        s: {
            "n": int(len(g)),
            "min": int(g["index"].min()),
            "max": int(g["index"].max()),
            "indices": sorted(int(i) for i in g["index"]),
        }
        for s, g in m.groupby("split")
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    cs, dpi = cfg["ct_screen"], cfg["groups"]["fig_dpi"]
    t0 = time.time()
    excl = repo_path(cfg["paths"]["processed_dir"]) / "exclusions.csv"
    h0 = hashlib.sha256(excl.read_bytes()).hexdigest()
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    feats = np.load(repo_path(cfg["groups"]["tier2"]["feats_npy"]))
    rev = cs_.load_reviews(cfg, meta)
    r2 = rev[rev["round"] == 2]
    assert (
        r2["verdict"].value_counts().to_dict()
        == {"not_ct": cs["round2_expected"]["not_ct"], "ct": cs["round2_expected"]["ct"]}
        and len(r2) == cs["round2_expected"]["reviewed"]
    )
    assert (
        split_class_table(meta, r2.loc[r2["verdict"] == "ct", "basename"].tolist())
        == cs["round2_expected_ct_by_split_class"]
    )
    conf_names = rev.loc[rev["verdict"].isin(["ct", "ref_excluded"]), "basename"].tolist()
    cum = split_class_table(meta, conf_names)
    print("cumulative confirmed CT incl. c00260 (67):", cum)
    if len(conf_names) != 67 or cum != cs["cumulative_expected_by_split_class_incl_ref"]:
        raise SystemExit(
            f"===== QUESTION =====\nTASK: P2.3d\nBLOCKER: cumulative class x split table differs\nEVIDENCE: got {cum} (n={len(conf_names)}), expected {cs['cumulative_expected_by_split_class_incl_ref']}\n===================="
        )
    old = json.loads(
        repo_path(
            cfg["paths"]["metrics_dir"],
        )
        .joinpath("p2_ct_candidates.json")
        .read_text()
    )
    df = cs_.scores(meta, feats, rev, cfg, n_confirmed=67)
    df.drop(columns=["processed_path"]).to_parquet(repo_path(cs["scores_parquet"]), index=False)
    # round 3
    r3c = cs["round3"]
    new = df[df["reviewed_round"].isna()]
    cand = (
        new[new["max_cos_confirmed"] >= r3c["min_cos_confirmed"]]
        .sort_values(["max_cos_confirmed", "basename"], ascending=[False, True])
        .reset_index(drop=True)
    )
    cand["caught_by"] = "cos"
    cand["tile"] = [f"E{k:02d}" for k in range(1, len(cand) + 1)]
    per = r3c["tiles_per_figure"]
    n_tot = len(cand)
    fig_dir = repo_path(cfg["paths"]["figures_dir"])
    figs = []
    for k, (name, part, title, note) in enumerate(
        (
            (
                "p2_ct_candidates_r3.png",
                cand.iloc[:per],
                "P2.3d CT screen, round-3 candidates (evidence only, no exclusion): processed 256² images",
                None,
            ),
            (
                "p2_ct_candidates_r3b.png",
                cand.iloc[per : 2 * per],
                "P2.3d CT screen, round-3 candidates, continued",
                None,
            ),
        )
    ):
        if len(part):
            cs_.draw_tiles(
                part,
                fig_dir / name,
                title,
                r3c["tile_cols"],
                dpi,
                f"{n_tot} round-3 candidates in total; tiles {part['tile'].iloc[0]}–{part['tile'].iloc[-1]} here.",
                RULE_NOTE_R3,
            )
            figs.append(f"reports/figures/{name}")
    unshown = max(0, n_tot - 2 * per)
    bins = {
        f"[{lo:.2f}, {min(hi, 1.0):.2f}{']' if hi > 1 else ')'}": int(
            ((cand["max_cos_confirmed"] >= lo) & (cand["max_cos_confirmed"] < hi)).sum()
        )
        for lo, hi in cfg["ct_screen"]["round3_bins"]
    }
    ct_names = rev.loc[rev["verdict"] == "ct", "basename"].tolist()
    a10 = {
        "limit_train_no_tumor": cs["a10_limit_train_no_tumor"],
        "train_no_tumor_ct_confirmed": cum.get("train/no", 0),
        "limit_exceeded": cum.get("train/no", 0) > cs["a10_limit_train_no_tumor"],
        "action": "Director escalation pending; exclusions.csv NOT changed",
    }
    assert hashlib.sha256(excl.read_bytes()).hexdigest() == h0 and len(pd.read_csv(excl)) == 10
    old_m = {k: v for k, v in old["metrics"].items() if k != "all_images"}
    metrics = {
        "summary": {
            "n_images": 6000,
            "round2_verdicts": r2["verdict"].value_counts().to_dict(),
            "round2_ct_by_split_class": cs["round2_expected_ct_by_split_class"],
            "confirmed_ct_new": len(ct_names),
            "confirmed_used_for_cosine": len(conf_names),
            "cumulative_confirmed_by_split_class_incl_c00260": cum,
            "a10_five_percent_stop": a10,
            "centering_rows": 4994,
            "round3_rule": f"not reviewed AND max_cos_confirmed >= {r3c['min_cos_confirmed']}",
            "n_round3_candidates": n_tot,
            "n_round3_shown": int(min(n_tot, 2 * per)),
            "n_round3_unshown": unshown,
            "round3_cos_bins": bins,
            "round3_by_split_class": {
                f"{s}/{c}": int(v) for (s, c), v in cand.groupby(["split", "class"]).size().items()
            },
            "confirmed_ct_filename_index_ranges_incl_c00260": index_ranges(meta, conf_names),
            "exclusions_csv_unchanged": True,
            "exclusions_rows": 10,
        },
        "round3_candidates": cand.drop(columns=["processed_path"])
        .assign(
            figure=lambda d: np.where(
                d.index < per, "p2_ct_candidates_r3.png", np.where(d.index < 2 * per, "p2_ct_candidates_r3b.png", "")
            )
        )
        .to_dict("records"),
        "all_images": df.drop(columns=["processed_path", "nearest_confirmed", "is_excluded"]).to_dict("records"),
        "history_P2-AUD-002": {
            "run_id": old["run_id"],
            "timestamp": old["timestamp"],
            "git_hash": old["git_hash"],
            "metrics": old_m,
        },
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_ct_candidates.json",
        run_id=RUN_ID,
        phase=2,
        task="AUD",
        cfg=cfg,
        split="official_train+official_test (read-only audit, class-blind)",
        artifacts=figs + [cs["scores_parquet"], cs["review_file"]],
        metrics=metrics,
    )
    print(
        f"done in {time.time() - t0:.0f}s | round-3 candidates {n_tot} (unshown {unshown}) | bins {bins} | by split/class {metrics['summary']['round3_by_split_class']}"
    )
    print(
        {
            s: (v["n"], v["min"], v["max"])
            for s, v in metrics["summary"]["confirmed_ct_filename_index_ranges_incl_c00260"].items()
        }
    )


if __name__ == "__main__":
    main()
