"""P2.3c tests: CT review file, 6,000-row score table, split_group unchanged, tier-2 pairs share split_group_all."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from btmri.preprocessing import split_groups as sg
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/splits.yaml")
META = repo_path(CFG["paths"]["metadata_parquet"])
JCT = repo_path("reports/metrics/p2_ct_candidates.json")
built = META.exists() and JCT.exists() and repo_path(CFG["ct_screen"]["scores_parquet"]).exists()
real = pytest.mark.skipif(not built, reason="run `make ct-screen` first")


def test_review_file_unique_and_counts():
    rev = pd.DataFrame(yaml.safe_load(repo_path("configs/ct_review.yaml").read_text())["reviews"])
    assert rev["basename"].is_unique
    r1, r2 = rev[rev["round"] == 1], rev[rev["round"] == 2]
    assert r1["verdict"].value_counts().to_dict() == CFG["ct_screen"]["r1_expected"]
    assert len(r2) == 105 and r2["verdict"].value_counts().to_dict() == {"not_ct": 87, "ct": 18}
    r3 = rev[rev["round"] == 3]
    assert (
        len(r3) == 160
        and (r3["verdict"] == "not_ct").all()
        and set(rev["round"]) == {1, 2, 3}
        and r2["tile"].is_unique
        and r3["tile"].is_unique
    )


@pytest.mark.data
@real
def test_cumulative_counts_and_scores_match_reviews():
    meta = pd.read_parquet(META)
    rev = pd.DataFrame(yaml.safe_load(repo_path("configs/ct_review.yaml").read_text())["reviews"])
    conf = rev[rev["verdict"].isin(["ct", "ref_excluded"])]
    assert len(conf) == 67
    m = meta.set_index("basename").loc[conf["basename"]]
    got = {f"{s}/{c}": int(v) for (s, c), v in m.groupby(["split", "class_code"]).size().items()}
    assert got == CFG["ct_screen"]["cumulative_expected_by_split_class_incl_ref"]
    sc = pd.read_parquet(repo_path(CFG["ct_screen"]["scores_parquet"]))
    assert sc["reviewed_round"].notna().sum() == 54 + 105 + 0 and sc["verdict"].eq("ct").sum() == 63


@pytest.mark.data
@real
def test_review_basenames_in_metadata():
    rev = pd.DataFrame(yaml.safe_load(repo_path("configs/ct_review.yaml").read_text())["reviews"])
    assert set(rev["basename"]) <= set(pd.read_parquet(META)["basename"])


@pytest.mark.data
@real
def test_all_images_table_has_6000_rows():
    m = json.loads(JCT.read_text())
    assert (
        len(m["metrics"]["all_images"]) == 6000
        and m["run_id"] == "P2-AUD-003"
        and "history_P2-AUD-002" in m["metrics"]
        and m["metrics"]["closure"]["run_id"] == "P2-AUD-004"
    )
    assert m["metrics"]["closure"]["closed"] and [t["n_new_ct"] for t in m["metrics"]["closure"]["yield_table"]] == [
        45,
        18,
        0,
    ]
    assert len(pd.read_parquet(repo_path(CFG["ct_screen"]["scores_parquet"]))) == 6000
    assert len(pd.read_csv(repo_path("data/processed/exclusions.csv"))) == 73


@pytest.mark.data
@real
def test_split_group_unchanged_and_tier2_pairs_share_split_group_all():
    ctx = sg.build_ctx(CFG)
    feats = np.load(repo_path(CFG["groups"]["tier2"]["feats_npy"]))
    new = sg.assign_groups(ctx, CFG, feats)
    old = sg.assign_groups(ctx, CFG, feats, all_tier2=False)
    assert new["split_group"].tolist() == old["split_group"].tolist()
    saved = ctx.meta["split_group"].astype(object).where(ctx.meta["split_group"].notna(), "")
    assert saved.tolist() == new["split_group"].tolist()
    ia, ib = sg.tier2_edges_all(ctx, feats, CFG["groups"]["tier2"]["cosine"])
    v = ctx.meta["split_group_all"].to_numpy()
    assert (v[ia] == v[ib]).all()
    cross = ctx.is_train[ia] != ctx.is_train[ib]
    assert cross.any()  # pool-test pairs exist and are all linked
