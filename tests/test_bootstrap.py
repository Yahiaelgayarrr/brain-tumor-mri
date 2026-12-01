"""Cluster bootstrap (D-012 A9/A14)."""

import numpy as np
import pandas as pd
import pytest

from btmri.eval.bootstrap import cluster_bootstrap


def _df(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, 60)
    g = np.repeat(np.arange(60), sizes)
    return pd.DataFrame({"g": [f"g{i}" for i in g], "x": rng.random(len(g))})


def test_whole_clusters_are_resampled_together():
    df = _df()
    size = df.groupby("g").size()

    def fn(d: pd.DataFrame) -> float:
        counts = d.groupby("g").size()
        assert (counts % size.loc[counts.index] == 0).all()  # every drawn cluster arrives complete
        return float(d["x"].mean())

    out = cluster_bootstrap(fn, df, "g", n=50)
    assert (
        out["lo"] <= out["point"] <= out["hi"]
        and out["point"] == pytest.approx(df["x"].mean())
        and out["n_degenerate"] == 0
    )


def test_deterministic_with_seed_and_dict_results():
    df = _df()

    def fn(d):
        return {"mean": float(d["x"].mean()), "max": float(d["x"].max())}

    a, b = cluster_bootstrap(fn, df, "g", n=200, seed=42), cluster_bootstrap(fn, df, "g", n=200, seed=42)
    assert a == b and cluster_bootstrap(fn, df, "g", n=200, seed=1) != a
    assert a["mean"]["lo"] <= a["mean"]["point"] <= a["mean"]["hi"]


def test_cluster_interval_is_wider_than_image_interval():
    """Ten copies of each value in one cluster: drawing single images would pretend there is 10x more information."""
    x = np.repeat(np.random.default_rng(0).random(40), 10)
    df = pd.DataFrame({"cluster": np.repeat(np.arange(40), 10), "image": np.arange(400), "x": x})

    def fn(d):
        return float(d["x"].mean())

    wide, narrow = cluster_bootstrap(fn, df, "cluster", n=500), cluster_bootstrap(fn, df, "image", n=500)
    assert wide["hi"] - wide["lo"] > 2 * (narrow["hi"] - narrow["lo"])


def test_degenerate_resamples_are_counted():
    df = pd.DataFrame({"g": ["a", "b", "c", "d"], "pos": [1, 0, 0, 0]})
    out = cluster_bootstrap(lambda d: float("nan") if d["pos"].sum() == 0 else 1.0, df, "g", n=300)
    assert 0 < out["n_degenerate"] < 300 and out["point"] == out["lo"] == out["hi"] == 1.0
