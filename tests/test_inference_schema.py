"""P6 ``predict()`` output schema on synthetic images. Input-error tests need no model; the rest skip if models/ is absent."""

from __future__ import annotations

import importlib
import io
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from btmri.inference import DISCLAIMER, InputError, predict
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config(repo_path("configs/p6_inference.yaml"))
WEIGHTS = [
    repo_path(CFG["paths"]["models_dir"]) / CFG[k]["run_id"] / CFG[k]["weights"]
    for k in ("classifier", "plane", "segmenter")
]
needs_models = pytest.mark.skipif(
    not all(p.is_file() for p in WEIGHTS), reason="models/ checkpoints are absent (git-ignored)"
)
pp = importlib.import_module("btmri.inference.predict")  # the module; the package attribute is the function
KEYS = {
    "schema_version",
    "input",
    "preprocessing",
    "detection",
    "classification",
    "plane",
    "segmentation",
    "location",
    "gradcam",
    "warnings",
    "notes",
    "models",
    "latency_ms",
    "device",
    "disclaimer",
}
H, W = 301, 362


def head() -> np.ndarray:
    gray = np.zeros((H, W), np.uint8)
    cv2.ellipse(gray, (200, 140), (95, 115), 0, 0, 360, 110, -1)
    cv2.circle(gray, (235, 110), 22, 200, -1)
    return gray


def png(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def force(monkeypatch, probs: list[float], square: bool = True) -> None:
    """Fix the classifier output (order gl, me, pi, no) and the segmenter mask, to walk a chosen path deterministically."""
    mask = np.zeros((256, 256), bool)
    if square:
        mask[60:100, 150:190] = True
    monkeypatch.setattr(
        pp, "classify_rotations", lambda x, models=None, batch=None: np.tile(np.array(probs, float), (4, 1))
    )
    monkeypatch.setattr(pp, "segment_processed", lambda x, models=None: pp.SegResult(mask, mask))


def check_schema(out: dict, shape: tuple[int, int]) -> None:
    assert set(out) == KEYS
    assert out["schema_version"] == "1.0" and out["disclaimer"] == DISCLAIMER
    assert [n["code"] for n in out["notes"] if n["code"] == "cpu_numerics"] == (
        ["cpu_numerics"] if out["device"]["type"] == "cpu" else []
    )
    for item in out["warnings"] + out["notes"]:
        assert set(item) == {"code", "severity", "message"} and item["message"]
    assert out["input"]["original_shape"] == list(shape)
    seg, cam = out["segmentation"], out["gradcam"]
    assert seg["mask"].dtype == np.uint8 and seg["mask"].shape == shape and set(np.unique(seg["mask"])) <= {0, 255}
    assert seg["mask_processed"].dtype == np.uint8 and seg["mask_processed"].shape == (256, 256)
    assert (
        cam["map"].dtype == np.float32
        and cam["map"].shape == shape
        and 0 <= cam["map"].min()
        and cam["map"].max() <= 1 + 1e-6
    )
    assert isinstance(out["detection"]["tumor"], bool) and 0 <= out["detection"]["p_tumor"] <= 1
    assert set(out["classification"]["probabilities"]) == {"gl", "me", "pi", "no"}
    assert abs(sum(out["classification"]["probabilities"].values()) - 1) < 1e-6
    assert set(out["plane"]["probabilities"]) == {"ax", "co", "sa"} and out["plane"]["used"] in {"ax", "co", "sa"}
    assert isinstance(out["location"]["sentence"], str) and isinstance(out["warnings"], list)
    assert set(out["models"]) == {"classifier", "plane", "segmenter"}
    for entry in out["models"].values():
        assert (
            set(entry) == {"run_id", "file", "sha256"}
            and len(entry["sha256"]) == 64
            and not entry["file"].startswith("/")
        )
    assert {"preprocessing", "classification", "plane", "segmentation", "location", "gradcam", "total"} <= set(
        out["latency_ms"]
    )
    assert set(out["device"]) == {"type", "precision", "batch"}
    assert set(out["device"]["batch"]) == {"classifier", "plane", "segmenter", "gradcam"}


# ------------------------------------------------------------------ input errors (no model needed)
@pytest.mark.parametrize(
    "bad",
    [
        b"this is not an image",
        b"",
        b"\x89PNG\r\n\x1a\n truncated",
        123,
        None,
        ["a"],
        np.zeros((0, 0), np.uint8),
        np.zeros((10, 10), np.float32),
        np.zeros((10, 10, 2), np.uint8),
    ],
)
def test_input_error(bad):
    with pytest.raises(InputError):
        predict(bad)


def test_input_error_for_truncated_unsupported_format_and_mode(tmp_path):
    with pytest.raises(InputError, match="unsupported file format"):
        predict(png(head(), "BMP"))
    with pytest.raises(InputError):
        predict(png(head())[:200])  # truncated PNG
    with pytest.raises(InputError, match="mode"):
        predict(Image.fromarray(head().astype(np.uint16) * 100))  # 16-bit would be clipped by the "L" conversion
    with pytest.raises(InputError, match="not found"):
        predict(tmp_path / "missing.png")
    with pytest.raises(InputError, match="rotate"):
        predict(head(), rotate=45)
    with pytest.raises(InputError, match="plane_override"):
        predict(head(), plane_override="oblique")


# ------------------------------------------------------------------ A22: the CPU note is rendered from the parity JSON
def expected_cpu_note() -> str:
    """The A22 template, written out here independently of the code, filled from the JSON."""
    row = json.loads(repo_path("reports/metrics/p6_parity.json").read_text())["metrics"]["diagnostics"]["classifier"][
        "cpu_fp32_batch1"
    ]
    return (
        "Reported results were computed on GPU (bf16). On CPU, borderline images can get a different answer "
        f"({row['n'] - row['n_decision_agree']} of {row['n']} validation decisions differed; see p6_parity.json)."
    )


def test_cpu_note_text_matches_the_json():
    note = pp.cpu_numerics_note()
    assert note == {"code": "cpu_numerics", "severity": "note", "message": expected_cpu_note()}


# ------------------------------------------------------------------ schema (models)
@pytest.mark.models
@needs_models
def test_cpu_predict_carries_the_note_and_runs_without_padding():
    out = predict(head(), device="cpu")
    check_schema(out, (H, W))
    assert out["device"] == {
        "type": "cpu",
        "precision": "fp32",
        "batch": {"classifier": 4, "plane": 1, "segmenter": 1, "gradcam": 1},
    }
    assert [n["message"] for n in out["notes"] if n["code"] == "cpu_numerics"] == [expected_cpu_note()]


@pytest.mark.models
@pytest.mark.gpu
@needs_models
def test_gpu_batches_are_the_evaluation_batches():
    from btmri.inference import load_models

    m = load_models()
    if m.device.type != "cuda":
        pytest.skip("this machine has no CUDA device")
    assert m.batch == {"classifier": 32, "plane": 32, "segmenter": 16, "gradcam": 16}
    x = np.zeros((256, 256), np.uint8)
    x[60:180, 80:150] = 90
    turned = pp.rotations(x)
    assert np.array_equal(turned[0], x) and np.array_equal(
        turned[1], np.rot90(x, k=-1)
    )  # slot 1 = 90 degrees clockwise
    assert turned[1][80:150, 76:196].all() and np.array_equal(np.rot90(turned[3], k=-1), x)
    batch = pp._batch(turned, 32, m)
    assert batch.shape == (32, 3, 256, 256) and all(bool((batch[i] == batch[0]).all()) for i in range(4, 32))
    probs = pp.classify_rotations(x, m)
    assert probs.shape == (4, 4) and np.allclose(probs.sum(1), 1)


@pytest.mark.models
@needs_models
def test_tumor_path(monkeypatch):
    force(monkeypatch, [0.05, 0.85, 0.05, 0.05])
    out = predict(head())
    check_schema(out, (H, W))
    assert out["detection"] == {**out["detection"], "tumor": True, "decision": "tumor", "threshold": 0.5}
    assert out["classification"]["type"] == "me" and out["classification"]["type_name"] == "meningioma"
    assert out["gradcam"]["target_class"] == "me"
    seg = out["segmentation"]
    assert seg["ran"] and seg["area_px_processed"] == 1600 and seg["area_px"] > 0 and seg["min_area"] == 42
    ys, xs = np.nonzero(seg["mask"])
    assert seg["bbox"] == [xs.min(), ys.min(), xs.max(), ys.max()]
    assert out["location"]["available"] and "approximate, 2D slice" in out["location"]["sentence"]
    assert out["warnings"] == []


@pytest.mark.models
@needs_models
def test_no_tumor_path_and_threshold_rule(monkeypatch):
    force(monkeypatch, [0.2, 0.2, 0.09, 0.51])  # P(tumor) = 0.49 < 0.5
    out = predict(png(head()))
    check_schema(out, (H, W))
    assert (
        not out["detection"]["tumor"]
        and out["classification"]["type"] is None
        and out["gradcam"]["target_class"] == "no"
    )
    assert (
        not out["segmentation"]["ran"] and out["segmentation"]["bbox"] is None and not out["segmentation"]["mask"].any()
    )
    assert out["location"]["sentence"] == "No tumor region found." and not out["location"]["available"]
    force(monkeypatch, [0.2, 0.2, 0.1, 0.5])  # P(tumor) = 0.5 is a tumor (A15: >=)
    assert predict(head())["detection"]["tumor"]


@pytest.mark.models
@needs_models
def test_tumor_with_empty_mask(monkeypatch):
    force(monkeypatch, [0.9, 0.04, 0.04, 0.02], square=False)
    out = predict(head())
    assert out["detection"]["tumor"] and out["segmentation"]["ran"] and out["segmentation"]["bbox"] is None
    assert out["location"]["sentence"] == "No tumor region found."


@pytest.mark.models
@needs_models
def test_plane_override_is_used_and_both_are_reported(monkeypatch):
    force(monkeypatch, [0.9, 0.04, 0.04, 0.02])
    base = predict(head())
    for override, code in (("sa", "sa"), ("coronal", "co")):
        out = predict(head(), plane_override=override)
        assert out["plane"]["override"] == code and out["plane"]["used"] == code
        assert out["plane"]["predicted"] == base["plane"]["predicted"]
    assert "side: not applicable" in predict(head(), plane_override="sagittal")["location"]["sentence"]
    assert base["plane"]["override"] is None and base["plane"]["used"] == base["plane"]["predicted"]


@pytest.mark.models
@needs_models
def test_rotate_90_is_clockwise_and_changes_the_original_shape():
    out = predict(head(), rotate=90)
    check_schema(out, (W, H))
    assert out["input"]["uploaded_shape"] == [H, W] and out["input"]["rotate"] == 90
    same = predict(np.ascontiguousarray(np.rot90(head(), k=-1)))  # rotating by hand gives the same result
    assert same["classification"]["probabilities"] == out["classification"]["probabilities"]
    assert out["preprocessing"]["crop_box"] == same["preprocessing"]["crop_box"]


@pytest.mark.models
@needs_models
def test_real_outputs_and_input_kinds_agree(tmp_path):
    path = tmp_path / "head.png"
    path.write_bytes(png(head()))
    outs = [predict(x) for x in (path, str(path), path.read_bytes(), Image.open(path), head())]
    for out in outs:
        check_schema(out, (H, W))
        assert out["classification"]["probabilities"] == outs[0]["classification"]["probabilities"]
    assert [o["input"]["source_type"] for o in outs] == ["path", "path", "bytes", "pil", "array"]


@pytest.mark.models
@needs_models
def test_blank_image_gives_only_the_fallback_warning():
    out = predict(np.zeros((128, 140), np.uint8))
    check_schema(out, (128, 140))
    assert out["preprocessing"]["fallback"] and [w["code"] for w in out["warnings"]] == ["no_brain_region"]


@pytest.mark.models
@needs_models
def test_models_are_loaded_once():
    from btmri.inference import load_models

    assert load_models() is load_models()
    m = load_models()
    assert round(m.temperature, 3) == 0.776 and m.threshold == 0.5 and m.min_area == 42
    assert m.class_order == ("gl", "me", "pi", "no") and m.plane_order == ("ax", "co", "sa")
