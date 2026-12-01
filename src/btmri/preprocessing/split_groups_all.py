"""P2.3c: tier-2 edges in ``split_group_all`` (D-007: clean-t2 = official-test images with no tier-2 neighbour in train).

``python -m btmri.preprocessing.split_groups_all --config configs/splits.yaml``  (after ``make groups``; ``make ct-screen``)

Why: until P2.3b the all-6,000 graph used NCC edges only, so a test image that a CNN sees as a neighbour of a train image (centered
cosine >= 0.87) could still count as "clean". Adding the same tier-2 edges to ``split_group_all`` closes that gap. ``split_group``
(official-train only, used for the dev folds) must not change: the run asserts byte-identical values and refuses to write otherwise.
Nothing is fitted on test images: the centering mean comes from the 4,994 official-train non-excluded rows (L1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from btmri.preprocessing import split_groups as sg
from btmri.utils.metrics_io import json_safe, load_config, repo_path
from btmri.utils.run_meta import build_run_record

RUN_ID = "P2-SPL-004"


def col_hash(col: pd.Series) -> str:
    """sha256 of a group column (NA -> empty string), the 'unchanged' proof for split_group."""
    return hashlib.sha256("\n".join("" if pd.isna(v) else str(v) for v in col).encode()).hexdigest()


def stats(ctx: sg.Ctx, ids: np.ndarray, cfg: dict) -> dict:
    """Largest group and test-to-train linkage of one split_group_all labelling."""
    g = cfg["groups"]
    lab = pd.factorize(pd.Series(ids))[0]
    st = sg.group_stats(ctx, lab, np.ones(len(ids), bool), ctx.pool | ctx.is_test, g["hist_bins"], int(ctx.pool.sum()))
    link = sg.test_linked_to_train(ctx, lab)
    return {
        "largest_group_images": st["largest_group_images"],
        "largest_group_pool_images": st["largest_group_pool_images"],
        "largest_group_test_images": st["largest_group_test_images"],
        "n_groups": st["n_groups"],
        "n_non_singleton_groups": st["n_non_singleton_groups"],
        "test_images_linked_to_train": link,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    cfg = load_config(ap.parse_args().config)
    t0 = time.time()
    ctx = sg.build_ctx(cfg)
    feats = np.load(repo_path(cfg["groups"]["tier2"]["feats_npy"]))
    before = sg.assign_groups(ctx, cfg, feats, all_tier2=False)
    after = sg.assign_groups(ctx, cfg, feats, all_tier2=True)
    meta_path = repo_path(cfg["paths"]["metadata_parquet"])
    meta = pd.read_parquet(meta_path)
    h_saved, h_new = (
        col_hash(meta["split_group"]),
        col_hash(pd.Series(np.where(after["split_group"] == "", None, after["split_group"]))),
    )
    assert h_saved == h_new and (after["split_group"] == before["split_group"]).all(), "split_group changed: STOP"
    sga_before_saved = meta["split_group_all"].astype(object).tolist()
    assert sga_before_saved in (before["split_group_all"].tolist(), after["split_group_all"].tolist()), (
        "saved split_group_all matches neither version"
    )
    s_before, s_after = stats(ctx, before["split_group_all"], cfg), stats(ctx, after["split_group_all"], cfg)
    meta["split_group_all"] = pd.array(after["split_group_all"].tolist(), dtype="string")
    meta.to_parquet(meta_path, index=False)

    # test: every pool-train/test pair with centered cosine >= c must share a split_group_all (also test-test)
    ia, ib = sg.tier2_edges_all(ctx, feats, cfg["groups"]["tier2"]["cosine"])
    v = meta["split_group_all"].to_numpy()
    pt = ctx.is_train[ia] != ctx.is_train[ib]
    n_pt = int(pt.sum())
    ok = bool((v[ia] == v[ib]).all())
    assert ok
    new_test = np.flatnonzero(ctx.is_test)
    clean_t2 = ctx.is_test & ~np.isin(v, np.unique(v[ctx.is_train]))
    clean_t2_before = ctx.is_test & ~np.isin(
        before["split_group_all"], np.unique(before["split_group_all"][ctx.is_train])
    )
    m = {
        "run_id": RUN_ID,
        "task": "P2.3c",
        "edges_added": f"centered tier-2 cosine >= {cfg['groups']['tier2']['cosine']} over all 6,000 images (train-train, train-test, test-test)",
        "split_group_unchanged": True,
        "split_group_sha256": h_new,
        "split_group_all_sha256": col_hash(meta["split_group_all"]),
        "n_tier2_edges_all": int(len(ia)),
        "n_tier2_edges_train_test": n_pt,
        "all_tier2_edges_share_group": ok,
        "before": s_before,
        "after": s_after,
        "clean_t2_test_images_before": int(clean_t2_before.sum()),
        "clean_t2_test_images_after": int(clean_t2.sum()),
        "clean_t2_per_class_after": {c: int((clean_t2 & (ctx.cls == c)).sum()) for c in sg.CLASSES},
        "clean_t2_note": "official-test images whose split_group_all contains no official-train image (excluded/dropped train images count: they are bridges)",
        "centering_rows": 4994,
        "n_test": int(len(new_test)),
    }
    jp = repo_path(cfg["paths"]["metrics_dir"]) / "p2_split_groups.json"
    rec = json.loads(jp.read_text())
    rec["metrics"]["split_group_all_tier2"] = json_safe(m)
    rec["metrics"]["split_group_all_tier2_provenance"] = json_safe(
        {
            k: v_
            for k, v_ in build_run_record(RUN_ID, 2, "SPL", cfg, int(cfg["seed"]), {}, [], "all_6000").items()
            if k in ("run_id", "timestamp", "git_hash", "git_dirty", "env", "seed")
        }
    )
    jp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"done in {time.time() - t0:.0f}s | largest {s_before['largest_group_images']} -> {s_after['largest_group_images']} | test linked to train "
        f"{s_before['test_images_linked_to_train']['n']} -> {s_after['test_images_linked_to_train']['n']} | split_group unchanged ({h_new[:10]})"
    )
    print(
        "per class before:",
        {c: s_before["test_images_linked_to_train"]["per_class"][c]["n"] for c in sg.CLASSES},
        "after:",
        {c: s_after["test_images_linked_to_train"]["per_class"][c]["n"] for c in sg.CLASSES},
    )


if __name__ == "__main__":
    main()
