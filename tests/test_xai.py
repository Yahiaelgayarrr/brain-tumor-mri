"""Grad-CAM wrapper, precision statistics and the XAI test-set gate. Tiny random CNNs on CPU; no project data or model."""

import json
from importlib.metadata import version
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import scale_cam_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from btmri.eval import gate
from btmri.utils.metrics_io import load_config, repo_path
from btmri.xai import gradcam, model_io, val_report
from btmri.xai import run as xai_run


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(3, 8, 7, 8, 3), nn.ReLU())
        self.b = nn.Sequential(nn.Conv2d(8, 8, 3, 4, 1), nn.ReLU())
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(self.b(self.a(x)).mean((2, 3)))


class _Capture(GradCAM):
    """Keeps the weighted activation sum (before ReLU) that the library itself computes."""

    def get_cam_image(self, *args, **kwargs):
        cam = super().get_cam_image(*args, **kwargs)
        self.low = np.float32(cam).copy()
        return cam


def test_library_output_is_its_scaling_function_applied_twice():
    """One call (min-max, then resize) is NOT the library's output: it min-maxes once more after the resize."""
    torch.manual_seed(0)
    model, x = _Net().eval(), torch.rand(4, 3, 256, 256)
    with _Capture(model, [model.b]) as cam:
        out = cam(x, [ClassifierOutputTarget(i) for i in range(4)])
    assert cam.low.shape == (4, 8, 8)
    once = scale_cam_image(np.maximum(cam.low, 0), (256, 256))
    assert np.abs(once - out).max() > 1e-5
    np.testing.assert_allclose(scale_cam_image(once), out, atol=1e-6)


# ------------------------------------------------------------------ btmri.xai.gradcam (P5.4, answers A1-A3)
def _tiny_batch():
    torch.manual_seed(0)
    return _Net().eval(), torch.rand(4, 3, 256, 256)


def test_a1_upsampling_equals_the_library_output():
    model, x = _tiny_batch()
    out = gradcam.compute_cams(model, x, [0, 1, 2, 3], model.b, 8)
    assert out.low.shape == (4, 8, 8) and out.logits.shape == (4, 4) and (out.low < 0).any()
    np.testing.assert_allclose(gradcam.upsample(out.low), out.library, atol=1e-6)
    with pytest.raises(AssertionError, match="low-resolution map"):
        gradcam.compute_cams(model, x, [0, 1, 2, 3], model.b, 16)
    assert not model.b._forward_hooks  # the library's hooks are released, also after a failure


def test_min_max_before_a_resize_changes_nothing_after_a_final_min_max():
    def minmax(m):
        return (m - m.min()) / (m.max() - m.min())

    m = np.random.default_rng(0).random((8, 8)).astype(np.float32) * 0.03 + 0.5

    def resize(a):
        return cv2.resize(a.astype(np.float32), (256, 256))

    np.testing.assert_allclose(minmax(resize(minmax(m))), minmax(resize(m)), atol=1e-5)
    np.testing.assert_allclose(resize(3 * m - 2), 3 * resize(m) - 2, atol=1e-5)  # affine-equivariance itself


def test_bf16_pass_returns_float32_maps():
    model, x = _tiny_batch()
    assert gradcam.to_float32(torch.ones(2, dtype=torch.bfloat16)).dtype == torch.float32
    with torch.backends.mkldnn.flags(enabled=False):  # oneDNN has no bf16 backward on this CPU; the real run is on CUDA
        out = gradcam.compute_cams(model, x, [0, 1, 2, 3], model.b, 8, autocast_dtype=torch.bfloat16)
    assert out.low.dtype == out.library.dtype == out.logits.dtype == np.float32
    np.testing.assert_allclose(gradcam.upsample(out.low), out.library, atol=1e-5)


def test_spearman_of_positive_parts_on_a_hand_example():
    a = np.array([1, 2, 3, 4, 5], float)
    b = np.array([1, 3, 2, 5, 4], float)  # rank differences 0, -1, 1, -1, 1 -> 1 - 6*4/(5*24) = 0.8
    assert gradcam.spearman_positive(a, b) == pytest.approx(0.8)
    # negative values are clipped to 0 first, so their order does not count
    assert gradcam.spearman_positive(np.array([-5.0, -1, 2, 3]), np.array([-1.0, -9, 4, 6])) == pytest.approx(1.0)
    assert np.isnan(gradcam.spearman_positive(np.array([-1.0, -2, -3]), a[:3]))


def test_equivalence_counts_all_zero_maps_and_applies_the_rule():
    peak = np.full((8, 8), -1.0, np.float32)
    peak[1, 1], peak[2, 2] = 2.0, 1.0
    far = np.full((8, 8), -1.0, np.float32)
    far[6, 6], far[2, 2] = 2.0, 1.0
    zero = np.full((8, 8), -1.0, np.float32)
    s = gradcam.equivalence(np.stack([peak, peak, zero, zero]), np.stack([peak, far, zero, peak]), tolerance_px=15)
    assert (s["n_argmax_within"], s["n_spearman_undefined"], s["n_all_zero_either"], s["n_all_zero_both"]) == (
        2,
        2,
        2,
        1,
    )
    assert not gradcam.equivalence_rule(s, 0.90, 0.95)["passed"]
    same = gradcam.equivalence(np.stack([peak, far]), np.stack([peak, far]), tolerance_px=15)
    assert gradcam.equivalence_rule(same, 0.90, 0.95)["outcome"] == "test run uses fp32 only"


def test_disagreement_profile_tells_a_swapped_peak_from_a_real_disagreement():
    a = np.zeros((1, 8, 8), np.float32)
    a[0, 1, 1], a[0, 6, 6] = 1.0, 0.99
    b = a.copy()
    b[0, 6, 6] = 1.01  # the second peak wins by a hair
    out = gradcam.disagreement_profile(a, b, np.array(["tumor"]), tolerance_px=15)
    assert out["n_farther_than_tolerance"] == 1 and out["a_value_at_b_argmax"]["q50"] > 0.95
    assert out["share_within_px"]["15"] == 0.0 and out["per_group"]["tumor"]["n"] == 1


def test_handcheck_numpy_upsampling_matches_the_library_functions():
    model, x = _tiny_batch()
    out = gradcam.compute_cams(model, x, [0, 1, 2, 3], model.b, 8)
    up = gradcam.upsample(out.low)
    for low, big in zip(out.low, up):
        np.testing.assert_allclose(val_report.plain_upsample(low, 256), big, atol=1e-4)
    assert not val_report.plain_upsample(-np.ones((8, 8)), 256).any()
    check = val_report.handcheck("a", "gl", "gl", out.low[0], up[0])
    assert [(p["x"], p["y"]) for p in check["points"]] == [(0, 0), (16, 16), (128, 128), (240, 240)]
    assert check["max_abs_difference_whole_map"] < 1e-4


# ------------------------------------------------------------------ btmri.xai.run: the test-set gate, on a fake model and data
class _Stages(nn.Module):
    """A ``layer3`` (16x16) / ``layer4`` (8x8) pair like the real ResNet, small enough for CPU."""

    def __init__(self):
        super().__init__()
        self.layer3 = nn.Sequential(nn.Conv2d(3, 4, 16, 16))
        self.layer4 = nn.Sequential(nn.Conv2d(4, 4, 2, 2))
        self.head = nn.Linear(4, 4)

    def forward(self, x):
        return self.head(self.layer4(torch.relu(self.layer3(x))).mean((2, 3)))


class _Fake(torch.utils.data.Dataset):
    def __init__(self, names):
        self.basenames = names

    def __len__(self):
        return len(self.basenames)

    def __getitem__(self, i):
        return torch.rand(3, 256, 256, generator=torch.Generator().manual_seed(i)), 0, self.basenames[i]


def _fake_run(tmp_path):
    names, order = ["a", "b", "c"], ["gl", "me", "pi", "no"]
    torch.manual_seed(0)
    clf = model_io.Classifier(
        "M",
        _Stages().eval(),
        {"fold": 0, "train": {"num_workers": 0}, "model": {"name": "fake"}},
        SimpleNamespace(order=order),
        1.0,
        0.5,
        "sha",
        torch.device("cpu"),
    )
    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7], [0.1, 0.7, 0.1, 0.1]])
    saved = pd.DataFrame(
        {
            "image_id": names,
            **{f"prob_{c}": probs[:, i] for i, c in enumerate(order)},
            "pred_threshold": ["gl", "no", "me"],
        }
    )
    log = tmp_path / "log.md"
    log.write_text(
        f"{gate.HEADING}\n\n| date | run | model | split | reason | json | note |\n|---|---|---|---|---|---|---|\n"
    )
    loaded = []

    def load_split(split, _clf):
        loaded.append(split)
        return xai_run.SplitData(
            pd.DataFrame({"basename": names, "class_code": ["gl", "no", "me"]}), _Fake(names), saved
        )

    env = xai_run.Env(
        experiments_md=log,
        metrics_dir=tmp_path,
        predictions_dir=tmp_path,
        figures_dir=tmp_path,
        load_classifier=lambda run_id: clf,
        expected_sha=lambda run_id: "sha",
        load_split=load_split,
    )
    cfg = load_config(repo_path("configs/xai.yaml"))
    cfg["gradcam"]["expected_n"] = {"val": 3, "internal_test": 3}
    return cfg, env, log, loaded


def _write_preflight(tmp_path, cfg, passed):
    metrics = {
        "equivalence": {"rule": {"passed": passed}},
        "checkpoint_sha256": "sha",
        "library_version": version("grad-cam"),
    }
    (tmp_path / f"{cfg['gradcam']['run_id']}.json").write_text(json.dumps({"metrics": metrics}))


def test_internal_test_needs_final_decision_and_preflight_before_anything_is_read(tmp_path):
    cfg, env, log, loaded = _fake_run(tmp_path)
    before = log.read_text()
    with pytest.raises(gate.GateError, match="--final"):
        xai_run.main(["--split", "internal_test"])
    with pytest.raises(gate.GateError, match="--final"):
        xai_run.run_split(cfg, "internal_test", env=env)
    with pytest.raises(gate.GateError, match="only"):
        xai_run.run_split(cfg, "official", final=True, env=env)
    with pytest.raises(gate.GateError, match="no validation pre-flight"):
        xai_run.run_split(cfg, "internal_test", final=True, env=env)
    _write_preflight(tmp_path, cfg, passed=False)
    for broken in (
        None,
        {"primary": "fp32", "secondary": "bf16", "text": "x", "recorded_at": "x"},
        {"primary": "bf16", "secondary": "fp32", "text": " ", "recorded_at": "x"},
    ):
        with pytest.raises(gate.GateError, match="precision decision"):
            xai_run.run_split(
                {**cfg, "gradcam": {**cfg["gradcam"], "precision_decision": broken}},
                "internal_test",
                final=True,
                env=env,
            )
    for key, value in (("checkpoint_sha256", "other"), ("library_version", "0.0")):
        path = tmp_path / f"{cfg['gradcam']['run_id']}.json"
        _write_preflight(tmp_path, cfg, passed=False)
        record = json.loads(path.read_text())
        record["metrics"][key] = value
        path.write_text(json.dumps(record))
        with pytest.raises(gate.GateError, match="differs from the validation"):
            xai_run.run_split(cfg, "internal_test", final=True, env=env)
    assert log.read_text() == before and not loaded


def test_internal_test_run_is_logged_once_and_saves_both_precisions(tmp_path):
    cfg, env, log, loaded = _fake_run(tmp_path)
    _write_preflight(tmp_path, cfg, passed=False)  # the rule failed on val; the recorded decision opens the run
    with torch.backends.mkldnn.flags(enabled=False):  # oneDNN has no bf16 backward on this CPU
        m = xai_run.run_split(cfg, "internal_test", final=True, env=env)
    assert m["primary_precision"] == "bf16" and m["bf16_vs_saved_decision"]["n_differ"] == len(
        m["bf16_vs_saved_decision"]["images"]
    )
    assert m["scoring_allowed"] == (m["bf16_vs_saved_decision"]["n_differ"] == 0)
    assert set(m["library_equality"]["per_variant"]) == {"fp32_layer4", "fp32_layer3", "bf16_layer4", "bf16_layer3"}
    assert set(m["n_all_zero"]) == set(m["library_equality"]["per_variant"])
    assert gate.logged_pairs(log)[-1] == ("M · gradcam", "internal_test") and "INCOMPLETE" not in log.read_text()
    z = np.load(tmp_path / "P5-XAI-003_internal_test_cam.npz")
    assert (
        z["layer4_low"].shape == (3, 8, 8)
        and z["layer3_low"].shape == (3, 16, 16)
        and z["layer4_low"].dtype == np.float32
    )
    assert z["layer4_low_bf16"].shape == (3, 8, 8) and z["layer3_low_bf16"].shape == (3, 16, 16)
    assert list(z["class_target"]) == ["gl", "no", "me"]
    with pytest.raises(gate.GateError, match="already evaluated"):
        xai_run.run_split(cfg, "internal_test", final=True, env=env)
    assert loaded == ["internal_test"]


def test_targets_come_from_the_saved_a15_decision():
    saved = pd.DataFrame(
        {
            "image_id": ["b", "a"],
            "prob_gl": [0.1, 0.3],
            "prob_me": [0.1, 0.15],
            "prob_pi": [0.1, 0.15],
            "prob_no": [0.7, 0.4],
            "pred_threshold": ["no", "gl"],
        }
    )
    order = ["gl", "me", "pi", "no"]
    target, p_tumor = xai_run.targets_from_saved(saved, ["a", "b"], order, 0.5)
    assert list(target) == [0, 3]  # "a": tumor by A15 although "no" is the largest probability
    np.testing.assert_allclose(p_tumor, [0.6, 0.3])
    with pytest.raises(RuntimeError, match="not the A15 decision"):
        xai_run.targets_from_saved(saved.assign(pred_threshold=["no", "no"]), ["a", "b"], order, 0.5)
