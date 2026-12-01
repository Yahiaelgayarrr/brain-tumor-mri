"""P1.3b: write the locked tier-1 duplicate clusters into ``data/processed/metadata.parquet``.
``python -m btmri.audit.assign_clusters --config configs/audit.yaml``

Columns added (all derived from files written by ``btmri.audit.duplicates``; threshold 0.98, D-005):
- dup_cluster_t1            : cluster id (= cluster_098 of dup_clusters_t1_candidates.parquet; connected component of
                              NCC >= 0.98 pairs plus exact pairs, "c" + smallest member row index)
- dup_cluster_t1_size       : number of images in the cluster
- dup_cluster_t1_has_train / _has_test / _spans_splits : cluster composition by official split
- test_has_train_match_t1   : TEST rows only: nearest TRAIN neighbour has NCC >= 0.98 (direct match). Train rows are <NA>
                              (the question is meaningless for them). Note: D-007's clean-t1 rule uses the CLUSTER
                              (dup_cluster_t1_has_train), which also catches chains through other test images.
P2 will union these clusters with cropped-image clusters and the wider split groups (D-005, D-018).
Idempotent: any previous dup_* columns are dropped first; ``make audit`` runs this right after ``metadata`` so a metadata
rebuild never loses them. The pre-existing columns are asserted unchanged.
"""

from __future__ import annotations

import argparse

import pandas as pd

from btmri.audit.duplicates import name
from btmri.utils.metrics_io import load_config, repo_path

NEW = [
    "dup_cluster_t1",
    "dup_cluster_t1_size",
    "dup_cluster_t1_has_train",
    "dup_cluster_t1_has_test",
    "dup_cluster_t1_spans_splits",
    "test_has_train_match_t1",
]


def assign(meta: pd.DataFrame, cand: pd.DataFrame, nn: pd.DataFrame, t: float) -> pd.DataFrame:
    """Return ``meta`` (previous dup columns removed) with the six tier-1 cluster columns appended."""
    base = meta.drop(columns=[c for c in NEW if c in meta.columns])
    col = f"cluster_{name(t)}"
    assert (cand["basename"].to_numpy() == base["basename"].to_numpy()).all(), (
        "candidate table must align with metadata"
    )
    assert (nn["basename"].to_numpy() == base["basename"].to_numpy()).all()
    cid = cand[col].reset_index(drop=True)
    sp = base["split"].reset_index(drop=True)
    g = pd.DataFrame({"cid": cid, "train": sp == "train", "test": sp == "test"}).groupby("cid")
    size, has_tr, has_te = g["cid"].transform("size"), g["train"].transform("any"), g["test"].transform("any")
    out = base.copy()
    out["dup_cluster_t1"] = cid.to_numpy()
    out["dup_cluster_t1_size"] = size.to_numpy().astype("int64")
    out["dup_cluster_t1_has_train"] = has_tr.to_numpy()
    out["dup_cluster_t1_has_test"] = has_te.to_numpy()
    out["dup_cluster_t1_spans_splits"] = (has_tr & has_te).to_numpy()
    match = pd.Series(pd.array((nn["nn_ncc_train"] >= t).to_numpy(), dtype="boolean"))
    match[(sp == "train").to_numpy()] = pd.NA
    out["test_has_train_match_t1"] = match.array
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    t = cfg["duplicates"]["locked_threshold"]
    pq = repo_path(cfg["metadata"]["parquet"])
    meta = pd.read_parquet(pq)
    d = repo_path(cfg["paths"]["processed_dir"])
    cand, nn = pd.read_parquet(d / "dup_clusters_t1_candidates.parquet"), pd.read_parquet(d / "dup_nn_t1.parquet")
    before = meta.drop(columns=[c for c in NEW if c in meta.columns])
    out = assign(meta, cand, nn, t)
    assert out[list(before.columns)].equals(before), "existing metadata columns must stay unchanged"
    assert len(out) == 6000 and out["dup_cluster_t1"].notna().all()
    out.to_parquet(pq, index=False, engine="pyarrow")
    ns = out[out["dup_cluster_t1_size"] > 1]
    print(
        f"wrote {pq}: {out.shape}; non-singleton train images {int((ns['split'] == 'train').sum())}, test {int((ns['split'] == 'test').sum())}; "
        f"clusters spanning splits {out.loc[out['dup_cluster_t1_spans_splits'], 'dup_cluster_t1'].nunique()}"
    )


if __name__ == "__main__":
    main()
