"""Non-torch rungs of the baseline ladder (D-010, A12, A14): their features, estimators and "logits".

Why: a CNN number means little without knowing what trivial inputs already reach. Each rung is a scikit-learn estimator plus one
feature function, so training and ``btmri.eval`` compute features with exactly the same code. The scale-only and 8x8-thumbnail
features and pipelines are the P2 probe code itself (not re-implemented).

* ``majority``      : no input; always the most frequent training class.
* ``scale_probe``   : the resize scale (256 / original crop side), the documented residual shortcut (A12).
* ``thumb_probe``   : 8x8 grayscale thumbnail of the processed image.
* ``logreg_pixels`` : the processed image shrunk to size x size grayscale, linear model on the pixels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from btmri.audit.features_p2 import THUMB_P_COLS
from btmri.audit.probe_features import thumbnail
from btmri.audit.probes import make_probe
from btmri.audit.probes_p2 import feature_frame
from btmri.data.datasets import _check_rows
from btmri.utils.metrics_io import repo_path

KINDS = ("majority", "scale_probe", "thumb_probe", "logreg_pixels")
MODEL_FILE = "model.joblib"
PROB_FLOOR = 1e-12  # log(0) guard: "logits" are log-probabilities, so softmax returns the estimator's probabilities


def is_baseline(cfg: dict) -> bool:
    """Torch model configs have no ``model.kind``."""
    return "kind" in cfg["model"]


def baseline_features(cfg: dict, rows: pd.DataFrame, final: bool = False) -> pd.DataFrame:
    """Feature matrix of ``cfg['model']`` aligned with ``rows``. Rows outside the dev set need ``final=True`` (L1/L5)."""
    _check_rows(rows, final)
    kind, names = cfg["model"]["kind"], rows["basename"].tolist()
    if kind == "majority":
        return pd.DataFrame({"none": np.zeros(len(names))})
    if kind not in KINDS:
        raise ValueError(f"unknown baseline kind {kind!r}; allowed: {KINDS}")
    path_col = cfg["data"]["variants"][cfg["data"]["image_variant"]]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "scale", path_col])
    meta = meta[meta["basename"].isin(set(names))].set_index("basename")
    if kind == "scale_probe":
        return feature_frame("ref_scale", rows[["basename"]], meta)
    size = 8 if kind == "thumb_probe" else int(cfg["model"]["size"])
    x = np.stack([thumbnail(repo_path(p), size) for p in meta.loc[names, path_col]])
    cols = THUMB_P_COLS if kind == "thumb_probe" else [f"px{i:04d}" for i in range(size * size)]
    return pd.DataFrame(x, columns=cols)


def build_estimator(spec: dict, X: pd.DataFrame):
    """Unfitted estimator. Probes: the P2 pipeline and parameters (``make_probe``, class_weight balanced); anything that is fitted
    (scaler, imputer, model) is inside the estimator and therefore sees training rows only (L4)."""
    kind = spec["kind"]
    if kind == "majority":
        return DummyClassifier(strategy="most_frequent")
    if kind in ("scale_probe", "thumb_probe"):
        return make_probe(spec["estimator"], X)
    if kind == "logreg_pixels":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(C=float(spec["C"]), max_iter=int(spec["max_iter"]))),
            ]
        )
    raise ValueError(f"unknown baseline kind {kind!r}; allowed: {KINDS}")


def predict_logits(estimator, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    """log(probabilities) in class-index order, so baselines go through the same prediction table as the CNNs."""
    if list(estimator.classes_) != list(range(n_classes)):
        raise ValueError(f"estimator classes {list(estimator.classes_)} are not 0..{n_classes - 1}")
    return np.log(np.clip(estimator.predict_proba(X), PROB_FLOOR, 1.0))
