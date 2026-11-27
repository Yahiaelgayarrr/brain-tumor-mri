"""Cluster bootstrap 95% confidence intervals (D-012, D-018 amendment A9/A14).

A bootstrap asks "how much would this number move with another sample of patients?" by re-drawing the data with replacement.
Images in one split group (copies, neighbouring slices) are not independent, so whole groups are drawn, never single images;
drawing single images would make the interval too narrow.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def cluster_bootstrap(fn: Callable[[pd.DataFrame], float | dict[str, float]], df: pd.DataFrame, cluster_col: str,
                      n: int = 1000, seed: int = 42) -> dict:
    """Point estimate and percentile interval of ``fn`` over ``n`` resamples of the clusters.

    ``fn`` returns a number, or a dict of numbers (all computed on the same resamples). A NaN result means "undefined on this
    resample" (e.g. a class was not drawn): it is left out of the percentiles and counted in ``n_degenerate``.
    Returns {"point", "lo" (2.5%), "hi" (97.5%), "n_degenerate"} or, for dict results, one such record per key.
    """
    if df[cluster_col].isna().any():
        raise ValueError(f"missing values in cluster column {cluster_col!r}")
    codes, uniques = pd.factorize(df[cluster_col])
    members = [np.flatnonzero(codes == i) for i in range(len(uniques))]
    point = fn(df)
    scalar = not isinstance(point, dict)
    point = {"value": point} if scalar else point
    draws = {k: np.full(n, np.nan) for k in point}
    rng = np.random.default_rng(seed)
    for b in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), size=len(members))])
        res = fn(df.iloc[idx])
        res = {"value": res} if scalar else res
        for k in point:
            draws[k][b] = res[k]
    out = {}
    for k, v in draws.items():
        ok = v[~np.isnan(v)]
        lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
        out[k] = {"point": float(point[k]), "lo": float(lo), "hi": float(hi), "n_degenerate": int(n - len(ok))}
    return out["value"] if scalar else out


def cluster_bootstrap_difference(fn: Callable[[pd.DataFrame], dict[str, float]], a: pd.DataFrame, cluster_a: str, b: pd.DataFrame,
                                 cluster_b: str, n: int = 1000, seed: int = 42) -> dict:
    """``fn(a) - fn(b)`` for two separate samples, with a percentile interval.

    Each resample draws the clusters of ``a`` and of ``b`` independently: the two sets share no image, so there is no pairing to keep.
    Returns {key: {"point", "lo", "hi", "n_degenerate"}}.
    """
    sides = []
    for df, col in ((a, cluster_a), (b, cluster_b)):
        if df[col].isna().any():
            raise ValueError(f"missing values in cluster column {col!r}")
        codes, uniques = pd.factorize(df[col])
        sides.append((df, [np.flatnonzero(codes == i) for i in range(len(uniques))]))
    point = {k: va - vb for (k, va), vb in zip(fn(a).items(), fn(b).values())}
    draws = {k: np.full(n, np.nan) for k in point}
    rng = np.random.default_rng(seed)
    for i in range(n):
        ra, rb = (fn(df.iloc[np.concatenate([m[j] for j in rng.integers(0, len(m), size=len(m))])]) for df, m in sides)
        for k in point:
            draws[k][i] = ra[k] - rb[k]
    out = {}
    for k, v in draws.items():
        ok = v[~np.isnan(v)]
        lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
        out[k] = {"point": float(point[k]), "lo": float(lo), "hi": float(hi), "n_degenerate": int(n - len(ok))}
    return out
