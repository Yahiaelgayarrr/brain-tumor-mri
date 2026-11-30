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


def fixed_names(meta: pd.DataFrame) -> list[str]:
    """Evenly spaced over each class's sorted basenames: deterministic, covers the planes, not chosen by outcome."""
    out = []
    for c in ("gl", "me", "pi", "no"):
        names = sorted(meta.loc[meta["class_code"] == c, "basename"])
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
    raw = repo_path(PARITY["raw_dir"])
    processed = {n: preprocess_upload(raw / meta.at[n, "rel_path"], params=m.preprocess_params) for n in names}
    return meta, names, m, processed


def test_preprocessing_is_pixel_exact(run):
    meta, names, _, processed = run
    for n in names:
        for array, column in ((processed[n].processed, "processed_z_path"), (processed[n].unzeroed, "processed_path")):
            saved = cv2.imread(str(repo_path(meta.at[n, column])), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(array, saved), f"{n}: {column}"


def test_classifier_probabilities_and_decisions(run):
    _, names, m, processed = run
    ref = pd.read_parquet(repo_path(PARITY["reference"]["cls_calibrated"])).set_index("image_id").loc[names]
    mine = np.stack([classify_processed(processed[n].processed, m) for n in names])
    diff = np.abs(mine - ref[[f"prob_{c}" for c in m.class_order]].to_numpy(float)).max(axis=1)
    decisions = [m.class_order[int(np.argmax(p))] if 1 - p[m.no_idx] >= m.threshold else "no" for p in mine]
    assert decisions == ref["pred_threshold"].tolist()
    assert diff.max() <= PARITY["prob_tolerance"], f"max |dp| {diff.max():.2e}; {(diff > PARITY['prob_tolerance']).sum()}/24 above"


def test_plane_probabilities(run):
    _, names, m, processed = run
    ref = pd.read_parquet(repo_path(PARITY["reference"]["plane"])).set_index("image_id")
    have = [n for n in names if n in ref.index]
    assert len(have) >= 20
    mine = np.stack([plane_processed(processed[n].processed, m) for n in have])
    saved = ref.loc[have, [f"prob_{c}" for c in m.plane_order]].to_numpy(float)
    assert (mine.argmax(1) == saved.argmax(1)).all()
    diff = np.abs(mine - saved).max()
    assert diff <= PARITY["prob_tolerance"], f"max |dp| {diff:.2e}"


def test_segmenter_dice(run):
    _, names, m, processed = run
    saved = load_masks(repo_path(PARITY["reference"]["seg_masks"]))
    for n in names:
        got = segment_processed(processed[n].processed, m)
        raw = dice_iou(got.raw, saved[n])[0]
        post = dice_iou(got.mask, remove_small_components(saved[n], m.min_area))[0]
        assert min(raw, post) >= PARITY["dice_tolerance"], f"{n}: Dice {raw:.6f} raw, {post:.6f} after min-area"
