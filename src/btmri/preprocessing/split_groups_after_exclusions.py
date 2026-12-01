"""P2.1b: split-group statistics AFTER the A10/A11 CT exclusions (block P2-SPL-005 in p2_split_groups.json).

``python -m btmri.preprocessing.split_groups_after_exclusions --config configs/splits.yaml``  (last step of ``make groups``)

The grouping EDGES are not changed by the exclusions (excluded images stay in the graph as bridges, D-019 A10 item 3), so the
``split_group`` / ``split_group_all`` columns must be byte-identical to P2.3c: the run compares their sha256 with the frozen values in
``configs/splits.yaml`` (ct_screen.frozen_group_hashes) and stops otherwise. What changes is the POOL (official train minus excluded
minus exact-duplicate drops) and therefore the 2% limit and the effective group sizes. Before/after are both computed here, from
the same function, so no number is typed by hand.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from btmri.preprocessing import split_groups as sg
from btmri.preprocessing.split_groups_all import col_hash
from btmri.utils.metrics_io import json_safe, load_config, repo_path
from btmri.utils.run_meta import build_run_record

RUN_ID = "P2-SPL-005"


def pool_stats(ctx: sg.Ctx, pool: np.ndarray, cfg: dict) -> dict:
    """Largest group, share of pool in non-singleton groups, size histogram and 2%-limit check for a given pool definition."""
    g = cfg["groups"]
    c2 = sg.Ctx(ctx.meta, ctx.pairs, ctx.exact, ctx.is_train, ctx.is_test, pool, ctx.cls, ctx.plane, ctx.sortkey)
    lab = pd.factorize(ctx.meta["split_group"].fillna("~"))[0]
    st = sg.group_stats(c2, lab, ctx.is_train, pool, g["hist_bins"], int(pool.sum()))
    limit = int(np.floor(g["max_group_frac"] * int(pool.sum())))
    return {
        "pool": int(pool.sum()),
        "limit_2pct": limit,
        "largest_group_pool_images": st["largest_group_pool_images"],
        "largest_group_pct_of_pool": st["largest_group_pct_of_pool"],
        "within_limit": bool(st["largest_group_pool_images"] <= limit),
        "n_groups": st["n_groups"],
        "n_non_singleton_groups": st["n_non_singleton_groups"],
        "pool_pct_in_non_singleton_groups": st["pool_pct_in_non_singleton_groups"],
        "size_histogram": st["size_histogram"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    ctx = sg.build_ctx(cfg)
    meta = ctx.meta
    frozen = cfg["ct_screen"]["frozen_group_hashes"]
    h = {"split_group": col_hash(meta["split_group"]), "split_group_all": col_hash(meta["split_group_all"])}
    assert h == frozen, f"group columns changed by the exclusions: {h} != {frozen}"
    ex = meta["is_excluded"].to_numpy().astype(bool)
    later = ex & (meta["exclusion_reason"] == "non_mri_ct").to_numpy() & (meta["dup_cluster_t1"] != "c00260").to_numpy()
    before_pool = ctx.is_train & ~(ex & ~later) & ~meta["dedup_drop"].to_numpy()
    after = pool_stats(ctx, ctx.pool, cfg)
    before = pool_stats(ctx, before_pool, cfg)
    assert (
        before["pool"] == 4956
        and after["pool"] == cfg["groups"]["pool_expected"]
        and after["limit_2pct"] == cfg["groups"]["limit_expected"]
    )
    assert after["within_limit"], "largest group exceeds the 2% limit after the exclusions: STOP"
    big = meta.loc[ctx.is_train & (meta["split_group"] == meta.loc[ctx.pool, "split_group"].value_counts().index[0])]
    block = {
        "run_id": RUN_ID,
        "task": "P2.1b",
        "title": "split-group statistics after the A10/A11 CT exclusions (edges unchanged)",
        "split_group_sha256": h["split_group"],
        "split_group_all_sha256": h["split_group_all"],
        "hashes_equal_to_frozen_p2_3c": True,
        "n_excluded_train": int((ex & ctx.is_train).sum()),
        "n_newly_excluded_train_ct": int((later & ctx.is_train).sum()),
        "before_exclusions": before,
        "after_exclusions": after,
        "largest_group_after": {
            "split_group": big["split_group"].iat[0],
            "classes": big.loc[ctx.pool[big.index], "class_code"].value_counts().to_dict(),
        },
        "note": "excluded images remain bridges in the graph; only the pool (effective group size) and the 2% limit changed",
    }
    jp = repo_path(cfg["paths"]["metrics_dir"]) / "p2_split_groups.json"
    rec = json.loads(jp.read_text())
    rec["metrics"]["after_a11_exclusions"] = json_safe(block)
    rec["metrics"]["after_a11_exclusions_provenance"] = json_safe(
        {
            k: v
            for k, v in build_run_record(RUN_ID, 2, "SPL", cfg, int(cfg["seed"]), {}, [], "official_train").items()
            if k in ("run_id", "timestamp", "git_hash", "git_dirty", "env", "seed")
        }
    )
    jp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"pool {before['pool']} -> {after['pool']} | limit {before['limit_2pct']} -> {after['limit_2pct']} | largest {before['largest_group_pool_images']} -> {after['largest_group_pool_images']} "
        f"| non-singleton {before['pool_pct_in_non_singleton_groups']:.2f}% -> {after['pool_pct_in_non_singleton_groups']:.2f}% | hashes equal to frozen"
    )


if __name__ == "__main__":
    main()
