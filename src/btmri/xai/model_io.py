"""The frozen classifier P3-CLS-006, loaded and fed exactly as the P3 evaluation did it (D-011/A15, D-016, A19).

Why reuse ``btmri.eval.runner``: an explanation or a counterfactual of "the model" is only about the evaluated model if the weights,
the preprocessing and the inference settings are the same ones. So nothing here re-implements them, and :func:`identity_check`
proves it on every image before any new number is produced.
"""

from __future__ import annotations

import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from btmri.eval import runner
from btmri.eval.calibration import apply_temperature, load_calibration
from btmri.eval.metrics import decide_threshold
from btmri.train.data import TaskSpec, task_spec
from btmri.train.engine import amp_dtype, predict
from btmri.utils.metrics_io import repo_path
from btmri.utils.paths import DATA, METRICS, MODELS, REPORTS
from btmri.utils.seed import set_seed

PREDICTIONS = REPORTS / "predictions"
TEST_NAME = re.compile(r"internal_test|official|clean_t|clean_test")


@dataclass
class Classifier:
    """The evaluated model plus everything needed to turn its logits into the reported decision."""

    run_id: str
    model: torch.nn.Module
    cfg: dict
    spec: TaskSpec
    temperature: float
    threshold: float
    checkpoint_sha256: str
    device: torch.device

    @property
    def order(self) -> list[str]:
        return list(self.spec.order)

    @property
    def no_idx(self) -> int:
        return self.order.index("no")


def load_classifier(run_id: str, models_dir: Path = MODELS, device: torch.device | None = None) -> Classifier:
    """``models/<run_id>`` in eval mode, with its calibration temperature and A15 threshold (both read, never changed)."""
    model_dir = models_dir / run_id
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
    spec = task_spec(cfg)
    temperature, threshold = load_calibration(model_dir)
    if temperature is None or threshold is None:
        raise ValueError(f"{model_dir}: calibration or threshold file missing")
    set_seed(int(cfg["seed"]))
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, sha = runner._load_model(model_dir, cfg, len(spec.order), device)  # the P3 evaluation's own loader
    return Classifier(run_id, model, cfg, spec, temperature, threshold, sha, device)


def evaluated_checkpoint_sha(run_id: str) -> str:
    """sha256 of the checkpoint recorded by the P3 validation evaluation."""
    return json.loads((METRICS / f"{run_id}_val.json").read_text())["metrics"]["checkpoint_sha256"]


def val_rows(fold: int) -> pd.DataFrame:
    """Fold-``fold`` validation rows from the guarded P2 loader, minus exclusions (as in the evaluation)."""
    rows = runner.load_rows("val", fold, False)
    return rows[~rows["basename"].isin(runner.load_exclusions())].reset_index(drop=True)


def val_dataset(rows: pd.DataFrame, clf: Classifier):
    """The evaluation dataset (processed_z PNG -> 3 channels -> ImageNet normalization); ``final=False`` refuses non-dev rows."""
    return runner.make_dataset(rows, clf.cfg, clf.spec, False)


def infer(clf: Classifier, dataset, fp32: bool = False) -> tuple[np.ndarray, list[str]]:
    """Raw logits and basenames in dataset order, no gradients.

    Default = the P3 evaluation's inference (mixed precision), which is what the saved predictions came from. ``fp32`` switches
    autocast off: Grad-CAM needs full precision, and the difference between the two is reported rather than assumed small.
    """
    dtype = torch.float32 if fp32 else amp_dtype()
    loader = runner._loader(dataset, clf.cfg)
    if fp32:
        clf.model.eval()
        logits, names = [], []
        with torch.no_grad():
            for x, _, b in loader:
                logits.append(clf.model(x.to(clf.device, dtype=dtype)).float().cpu())
                names += list(b)
        return torch.cat(logits).numpy(), names
    with torch.no_grad():
        logits, _, names = predict(clf.model, loader, clf.device, dtype)
    return logits, names


def calibrated(logits: np.ndarray, clf: Classifier) -> np.ndarray:
    """softmax(logits / T)."""
    return apply_temperature(logits, clf.temperature)


def decide(probs: np.ndarray, clf: Classifier) -> np.ndarray:
    """A15 decision per image as a class index."""
    return decide_threshold(probs, clf.threshold, clf.no_idx)


def identity_check(
    names: Sequence[str],
    logits: np.ndarray,
    saved: pd.DataFrame,
    saved_a15: pd.DataFrame,
    temperature: float,
    threshold: float,
    order: Sequence[str],
    tolerance: float,
) -> dict:
    """Recomputed calibrated probabilities and A15 decisions must equal the saved P3 ones for every image.

    ``saved`` holds raw logits (its ``prob_*`` columns are uncalibrated), ``saved_a15`` holds the calibrated probabilities and the
    A15 decision; both are compared. Raises ``RuntimeError`` (stop and ask) on any difference above ``tolerance``.
    """
    names, order = list(names), list(order)
    for frame in (saved, saved_a15):
        if frame["image_id"].duplicated().any() or set(frame["image_id"]) != set(names) or len(frame) != len(names):
            raise RuntimeError("saved predictions and recomputed images are not the same set")
    s = saved.set_index("image_id").loc[names]
    a = saved_a15.set_index("image_id").loc[names]
    mine = apply_temperature(logits, temperature)
    from_logits = apply_temperature(s[[f"logit_{c}" for c in order]].to_numpy(np.float32), temperature)
    stored = a[[f"prob_{c}" for c in order]].to_numpy(float)
    no_idx = order.index("no")
    decision = np.array(order)[decide_threshold(mine, threshold, no_idx)]
    out = {
        "n": len(names),
        "temperature": float(temperature),
        "threshold": float(threshold),
        "tolerance": float(tolerance),
        "max_abs_dp_vs_saved_logits": float(np.abs(mine - from_logits).max()),
        "max_abs_dp_vs_saved_calibrated_probs": float(np.abs(mine - stored).max()),
        "n_decisions_differ": int((decision != a["pred_threshold"].to_numpy()).sum()),
    }
    if (
        max(out["max_abs_dp_vs_saved_logits"], out["max_abs_dp_vs_saved_calibrated_probs"]) > tolerance
        or out["n_decisions_differ"]
    ):
        raise RuntimeError(f"identity check failed, stop and ask: {out}")
    return out


@contextmanager
def val_only_guard(allowed_images: Sequence[str | Path], roots: Sequence[Path] = (DATA, REPORTS)) -> Iterator[None]:
    """Raise the moment a test-set file, or an image outside ``allowed_images``, is opened (L1).

    Covers Python ``open`` (audit hook), ``pandas.read_parquet``/``read_csv`` and ``cv2.imread``; DataLoader workers are forked and
    inherit all of them, so a violation there fails the run too.
    """
    allowed = {os.path.realpath(p) for p in allowed_images}
    roots_real = [os.path.realpath(r) + os.sep for r in roots]
    state = {"on": True}

    def check_name(path) -> None:
        if not state["on"] or not isinstance(path, (str, bytes, os.PathLike)):
            return
        real = os.path.realpath(os.fsdecode(path))
        if any(real.startswith(r) for r in roots_real) and TEST_NAME.search(os.path.basename(real)):
            raise PermissionError(f"test-set file opened in a validation-only run: {real}")

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            check_name(args[0])

    sys.addaudithook(hook)  # cannot be removed, hence the on/off flag
    originals = (cv2.imread, pd.read_parquet, pd.read_csv)

    def imread(path, *args, **kwargs):
        if os.path.realpath(str(path)) not in allowed:
            raise PermissionError(f"image outside the validation set opened: {path}")
        return originals[0](path, *args, **kwargs)

    def checked(reader):
        def read(path, *args, **kwargs):
            check_name(path)
            return reader(path, *args, **kwargs)

        return read

    cv2.imread, pd.read_parquet, pd.read_csv = imread, checked(originals[1]), checked(originals[2])
    try:
        yield
    finally:
        state["on"] = False
        cv2.imread, pd.read_parquet, pd.read_csv = originals


def val_image_paths(rows: pd.DataFrame, cfg: dict) -> list[Path]:
    """processed_z image paths of exactly these rows; asserts they are all dev rows of the requested fold."""
    column = cfg["data"]["variants"][cfg["data"]["image_variant"]]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "role", "fold", column])
    meta = meta[meta["basename"].isin(set(rows["basename"]))]
    if len(meta) != len(rows) or not (meta["role"] == "dev").all() or not (meta["fold"] == int(cfg["fold"])).all():
        raise PermissionError("rows are not exactly dev rows of the validation fold")
    return [repo_path(p) for p in meta[column]]
