"""P2.1b closure of the class-blind CT screen (D-019 A11): per-round yield table, final counts, A11 10% limit check.

``python -m btmri.preprocessing.ct_closure --config configs/splits.yaml``  (after ``ct_screen_r3``; ``make ct-closure``)

A11 closure rule: review rounds of the next >= 50 highest-scoring unreviewed candidates (class-blind) until a round yields 0 new
confirmed CT. Round 1 -> 45 new CT, round 2 -> 18, round 3 (160 tiles) -> 0, so the screen is closed. The 562 unshown round-3
candidates (cosine < 0.54) stay unreviewed. Writes the block ``metrics.closure`` (run P2-AUD-004) into p2_ct_candidates.json,
keeping the P2-AUD-003 / P2-AUD-002 content. Excludes nothing itself: ``exclusions.py`` reads the same ``ct_review.yaml``.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from btmri.preprocessing.ct_screen import load_reviews
from btmri.utils.metrics_io import json_safe, load_config, repo_path
from btmri.utils.run_meta import build_run_record

RUN_ID = "P2-AUD-004"
RULE = (
    "A11 closure rule: review rounds of the next >= 50 highest-scoring unreviewed candidates (class-blind) until a round yields "
    "0 new confirmed CT; per-round yield reported; no filename-range rule (A11 condition 3)."
)


def closure_table(rev: pd.DataFrame) -> list[dict]:
    """One row per round: reviewed, new CT (verdict ct), their tile ids. Round 1's 54 include the 4 c00260 references."""
    rows = []
    for r, g in rev.groupby("round"):
        ct = g[g["verdict"] == "ct"]
        rows.append(
            {
                "round": int(r),
                "n_reviewed": int(len(g)),
                "n_new_ct": int(len(ct)),
                "ids": ct["tile"].tolist(),
                "verdicts": g["verdict"].value_counts().to_dict(),
                "basenames_new_ct": ct["basename"].tolist(),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    cs = cfg["ct_screen"]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    rev = load_reviews(cfg, meta)
    tab = closure_table(rev)
    got = [(t["round"], t["n_reviewed"], t["n_new_ct"]) for t in tab]
    if got != [(1, 54, 45), (2, 105, 18), (3, 160, 0)]:
        sys.exit(f"===== QUESTION =====\nTASK: P2.1b\nBLOCKER: closure table differs: {got}\n====================")
    conf = rev[rev["verdict"].isin(["ct", "ref_excluded"])]
    m = meta.set_index("basename").loc[conf["basename"]]
    final = {f"{s}/{c}": int(v) for (s, c), v in m.groupby(["split", "class_code"]).size().items()}
    if final != cs["cumulative_expected_by_split_class_incl_ref"] or len(conf) != 67:
        sys.exit(
            f"===== QUESTION =====\nTASK: P2.1b\nBLOCKER: final class x split counts {final} != expected\n===================="
        )
    pop = {f"{s}/{c}": int(v) for (s, c), v in meta.groupby(["split", "class_code"]).size().items()}
    pop_cls = meta["class_code"].value_counts().to_dict()
    lim = 0.10
    check = [
        {
            "class": c,
            "split": s,
            "n_ct": final.get(f"{s}/{c}", 0),
            "population": pop[f"{s}/{c}"],
            "pct": 100 * final.get(f"{s}/{c}", 0) / pop[f"{s}/{c}"],
            "within_10pct": final.get(f"{s}/{c}", 0) / pop[f"{s}/{c}"] <= lim,
        }
        for s in ("train", "test")
        for c in ("gl", "me", "pi", "no")
    ]
    check += [
        {
            "class": c,
            "split": "all",
            "n_ct": sum(v for k, v in final.items() if k.endswith("/" + c)),
            "population": int(pop_cls[c]),
            "pct": 100 * sum(v for k, v in final.items() if k.endswith("/" + c)) / pop_cls[c],
            "within_10pct": sum(v for k, v in final.items() if k.endswith("/" + c)) / pop_cls[c] <= lim,
        }
        for c in ("gl", "me", "pi", "no")
    ]
    assert all(r["within_10pct"] for r in check), "A11 10% limit exceeded: escalate"
    block = {
        "run_id": RUN_ID,
        "task": "P2.1b",
        "closed": True,
        "rule": RULE,
        "yield_table": tab,
        "unreviewed_round3_candidates": 722 - 160,
        "final_counts_by_split_class_incl_c00260": final,
        "n_confirmed_total": int(len(conf)),
        "n_new_ct_to_exclude": int((rev["verdict"] == "ct").sum()),
        "a11_limit_10pct_check": check,
        "a11_limit_pct": 100 * lim,
        "closure_statement": "round 3 (160 highest-cosine unreviewed candidates, all classes) yielded 0 new CT, so the screen is closed; 562 lower-scoring round-3 candidates (cosine < 0.54) stay unreviewed",
    }
    jp = repo_path(cfg["paths"]["metrics_dir"]) / "p2_ct_candidates.json"
    rec = json.loads(jp.read_text())
    assert (
        rec["metrics"]["summary"]["n_round3_candidates"] == 722 and rec["metrics"]["summary"]["n_round3_unshown"] == 562
    )
    rec["metrics"]["closure"] = json_safe(block)
    rec["metrics"]["closure_provenance"] = json_safe(
        {
            k: v
            for k, v in build_run_record(
                RUN_ID, 2, "AUD", cfg, int(cfg["seed"]), {}, [], "official_train+official_test (read-only audit)"
            ).items()
            if k in ("run_id", "timestamp", "git_hash", "git_dirty", "env", "seed")
        }
    )
    jp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print("closure table:", [(t["round"], t["n_reviewed"], t["n_new_ct"]) for t in tab], "| final:", final)
    print("A11 train/no:", next(r for r in check if r["split"] == "train" and r["class"] == "no"))


if __name__ == "__main__":
    main()
