"""P6 parity on a fixed set of 24 fold-0 validation images (6 per class): ``predict()`` internals vs the saved P2/P3/P4 outputs.

Dev images only; the full run over all validation images is ``python -m btmri.inference.parity``.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest

from btmri.eval.seg_metrics import remove_small_components
from btmri.eval.seg_predict import load_masks
from btmri.inference import classify_processed, load_models, preprocess_upload, segment_processed
from btmri.inference.parity import val_rows
from btmri.inference.predict import plane_processed
from btmri.preprocessing.standardize import dice_iou
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config(repo_path("configs/p6_inference.yaml"))
WEIGHTS = [repo_path(CFG["paths"]["models_dir"]) / CFG[k]["run_id"] / CFG[k]["weights"] for k in ("classifier", "plane", "segmenter")]
pytestmark = pytest.mark.skipif(not all(p.is_file() for p in WEIGHTS), reason="models/ checkpoints are absent (git-ignored)")
PER_CLASS = 6
PARITY = CFG["parity"]


def reference_order(meta: pd.DataFrame, key: str) -> list[str]:
    """The order in which the saved reference was computed (it fixes which images shared a batch)."""
    if key == "cls":
        return meta["basename"].tolist()
    return pd.read_parquet(repo_path(PARITY["reference"]["plane"]))["image_id"].tolist()


def split_batches(order: list[str], batch: int) -> tuple[list[str], list[str]]:
    full = len(order) // batch * batch
    return order[:full], order[full:]


def fixed_names(meta: pd.DataFrame) -> list[str]:
    """Evenly spaced over each class's sorted basenames, among images whose reference batches were full (A22 primary scope):
    deterministic, not chosen by outcome."""
    pool = set(split_batches(reference_order(meta, "cls"), 32)[0]) & set(split_batches(reference_order(meta, "plane"), 32)[0])
    out = []
    for c in ("gl", "me", "pi", "no"):
        names = sorted(n for n in meta.loc[meta["class_code"] == c, "basename"] if n in pool)
        out += [names[i] for i in np.linspace(0, len(names) - 1, PER_CLASS).round().astype(int)]
    return out


@pytest.fixture(scope="module")
def run():
    meta = val_rows(CFG)                      # asserts: dev, fold 0, on neither held-out list
    names = fixed_names(meta)
    assert len(set(names)) == 4 * PER_CLASS
    m = load_models()
    if m.device.type != "cuda":
        pytest.skip("the references were made on CUDA with bf16; this machine has no CUDA device")
    return meta, names, m, preprocess_all(meta, names, m)


def preprocess_all(meta: pd.DataFrame, names: list[str], m) -> dict:
    raw = repo_path(PARITY["raw_dir"])
    return {n: preprocess_upload(raw / meta.at[n, "rel_path"], params=m.preprocess_params) for n in names}


def test_preprocessing_is_pixel_exact(run):
    meta, names, _, processed = run
    for n in names:
        for array, column in ((processed[n].processed, "processed_z_path"), (processed[n].unzeroed, "processed_path")):
            saved = cv2.imread(str(repo_path(meta.at[n, column])), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(array, saved), f"{n}: {column}"


def classifier_diff(names: list[str], processed: dict, m, batch: int | None = None) -> float:
    """Max |dp| against the saved calibrated probabilities; also asserts the A15 decisions."""
    ref = pd.read_parquet(repo_path(PARITY["reference"]["cls_calibrated"])).set_index("image_id").loc[names]
    mine = np.stack([classify_processed(processed[n].processed, m, batch) for n in names])
    decisions = [m.class_order[int(np.argmax(p[:3]))] if 1 - p[m.no_idx] >= m.threshold else "no" for p in mine]
    assert m.no_idx == 3 and decisions == ref["pred_threshold"].tolist()
    return float(np.abs(mine - ref[[f"prob_{c}" for c in m.class_order]].to_numpy(float)).max())


def plane_diff(names: list[str], processed: dict, m, batch: int | None = None) -> float:
    ref = pd.read_parquet(repo_path(PARITY["reference"]["plane"])).set_index("image_id")
    mine = np.stack([plane_processed(processed[n].processed, m, batch) for n in names])
    saved = ref.loc[names, [f"prob_{c}" for c in m.plane_order]].to_numpy(float)
    assert (mine.argmax(1) == saved.argmax(1)).all()
    return float(np.abs(mine - saved).max())


def test_classifier_probabilities_and_decisions(run):
    _, names, m, processed = run
    diff = classifier_diff(names, processed, m)
    assert diff <= PARITY["prob_tolerance"], f"max |dp| {diff:.2e}"


def test_plane_probabilities(run):
    _, names, m, processed = run
    diff = plane_diff(names, processed, m)
    assert diff <= PARITY["prob_tolerance"], f"max |dp| {diff:.2e}"


def test_last_partial_batches_match_at_their_own_size(run):
    """The images the evaluation ran in a smaller last batch (classifier 16, plane 15) reproduce at that batch size."""
    meta, _, m, _ = run
    cls_rest = split_batches(reference_order(meta, "cls"), 32)[1]
    plane_rest = split_batches(reference_order(meta, "plane"), 32)[1]
    assert (len(cls_rest), len(plane_rest)) == (16, 15)
    processed = preprocess_all(meta, sorted(set(cls_rest) | set(plane_rest)), m)
    assert classifier_diff(cls_rest, processed, m, batch=len(cls_rest)) <= PARITY["prob_tolerance"]
    assert plane_diff(plane_rest, processed, m, batch=len(plane_rest)) <= PARITY["prob_tolerance"]


def test_segmenter_dice(run):
    _, names, m, processed = run
    saved = load_masks(repo_path(PARITY["reference"]["seg_masks"]))
    for n in names:
        got = segment_processed(processed[n].processed, m)
        raw = dice_iou(got.raw, saved[n])[0]
        post = dice_iou(got.mask, remove_small_components(saved[n], m.min_area))[0]
        assert min(raw, post) >= PARITY["dice_tolerance"], f"{n}: Dice {raw:.6f} raw, {post:.6f} after min-area"
