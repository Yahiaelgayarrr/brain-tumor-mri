"""P6.3 app smoke test (Streamlit AppTest) on fold-0 validation samples only. Skips only without models/ or data/raw."""

from __future__ import annotations

import json
import re

import pytest
from streamlit.testing.v1 import AppTest

from btmri.inference import DISCLAIMER
from btmri.inference.app_support import app_config, available_samples, check_samples, select_samples
from btmri.inference.guards import MISSED_TUMOR_TEXT
from btmri.utils.metrics_io import load_config, repo_path

CFG = app_config()
INF = load_config(repo_path("configs/p6_inference.yaml"))
WEIGHTS = [
    repo_path(INF["paths"]["models_dir"]) / INF[k]["run_id"] / INF[k]["weights"]
    for k in ("classifier", "plane", "segmenter")
]
needs_all = pytest.mark.skipif(
    not all(p.is_file() for p in WEIGHTS) or not available_samples(CFG),
    reason="models/ or data/raw is absent (git-ignored)",
)
LABELS = {s["key"]: s["label"] for s in CFG["samples"]}
TIMEOUT = 300


def start() -> AppTest:
    at = AppTest.from_file(str(repo_path("app/streamlit_app.py")), default_timeout=TIMEOUT)
    return at.run()


def pick(key: str) -> AppTest:
    at = start()
    at.selectbox(key="sample").select(LABELS[key]).run()
    assert not at.exception and not at.error
    return at


def text(at: AppTest) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [s.value for s in at.subheader])


def image_captions(at: AppTest) -> list[str]:
    return [img.caption for element in at.get("image") for img in element.proto.imgs]


def test_about_this_build_shows_the_same_text_as_the_command() -> None:
    from btmri.about import build_info, render_text

    at = start()
    assert not at.exception
    expander = next(e for e in at.expander if e.label == "About this build")
    assert render_text(build_info(device=None, verify=True)) in [c.value for c in expander.code]


@pytest.mark.data
def test_samples_follow_the_rules_and_are_validation_only() -> None:
    if not available_samples(CFG):
        pytest.skip("data/raw is absent")
    check_samples(CFG)
    assert {s["key"]: s["basename"] for s in CFG["samples"]} == select_samples(CFG)


def test_app_loads_with_the_disclaimer() -> None:
    at = start()
    assert not at.exception
    assert DISCLAIMER in text(at)


@pytest.mark.data
@pytest.mark.models
@needs_all
def test_meningioma_sample_shows_all_outputs() -> None:
    at = pick("meningioma")
    shown = text(at)
    assert DISCLAIMER in shown
    for part in (
        "Detection",
        "Tumor type",
        "Location",
        "Grad-CAM",
        "**Tumor: yes**",
        "**meningioma**",
        "Tumor region: ",
    ):
        assert part in shown
    assert "Model attention, not a diagnosis." in image_captions(at)
    assert "Predicted mask and bounding box" in image_captions(at)


@pytest.mark.data
@pytest.mark.models
@needs_all
def test_plane_override_changes_the_location_text() -> None:
    at = pick("meningioma")  # predicted sagittal
    at.selectbox(key="plane").select("axial").run()
    assert not at.exception
    assert any("posterior" in m.value or "anterior" in m.value for m in at.markdown)


def assert_auto_label(at: AppTest, plane: str) -> None:
    """The box holds "auto", shows this image's predicted plane, and that label is sent to the browser (set_value)."""
    box = at.selectbox(key="plane")
    label = f"Auto (predicted: {plane})"
    assert box.value == "auto"
    assert box.options == [label, "axial", "coronal", "sagittal"]
    assert box.proto.set_value and box.proto.raw_value == label


@pytest.mark.data
@pytest.mark.models
@needs_all
def test_plane_selector_follows_the_current_image() -> None:
    at = pick("meningioma")
    assert_auto_label(at, "sagittal")
    at.selectbox(key="sample").select(LABELS["no_tumor"]).run()
    assert not at.exception
    assert_auto_label(at, "axial")
    at.selectbox(key="sample").select(LABELS["rotated_demo"]).run()
    assert not at.exception
    assert at.selectbox(key="plane").value is not None


@pytest.mark.data
@pytest.mark.models
@needs_all
def test_manual_plane_stays_selected_across_samples() -> None:
    at = pick("meningioma")
    at.selectbox(key="plane").select("axial").run()
    at.selectbox(key="sample").select(LABELS["no_tumor"]).run()
    assert not at.exception
    assert at.selectbox(key="plane").value == "axial"


@pytest.mark.data
@pytest.mark.models
@needs_all
def test_no_tumor_sample() -> None:
    at = pick("no_tumor")
    assert DISCLAIMER in text(at)
    assert "No tumor region found." in [m.value for m in at.markdown]
    assert not at.warning


@pytest.mark.data
@pytest.mark.models
@needs_all
def test_rotated_demo_warns_until_turned_upright() -> None:
    at = pick("rotated_demo")
    assert MISSED_TUMOR_TEXT in [w.value for w in at.warning]
    at.selectbox(key="rotate").select(270).run()
    assert not at.exception
    assert MISSED_TUMOR_TEXT not in [w.value for w in at.warning]
    assert "**Tumor: yes**" in text(at)


@pytest.mark.data
@pytest.mark.models
@needs_all
def test_input_error_is_shown_without_a_traceback(monkeypatch) -> None:
    import streamlit as st

    import btmri.inference

    def refuse(*args, **kwargs):
        raise btmri.inference.InputError("the file is not a readable image")

    monkeypatch.setattr(btmri.inference, "predict", refuse)
    st.cache_data.clear()  # an earlier test may have cached this sample
    at = start()
    at.selectbox(key="sample").select(LABELS["meningioma"]).run()
    assert not at.exception
    assert [e.value for e in at.error] == ["the file is not a readable image"]
    assert DISCLAIMER in text(at)


def _load(name: str) -> dict:
    return json.loads(repo_path(CFG["about_json"][name]).read_text())["metrics"]


def _numbers(s: str) -> list[float]:
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]


def test_about_numbers_equal_the_json_values() -> None:
    """Expected values are looked up here independently of app_support, then compared with what is on the screen."""
    at = start()
    table = at.table[0].value
    cls = _load("classification")["rules"]["threshold"]["overall"]["ci95"]
    seg = _load("segmentation")["rows"]["primary"]["ci95"]["tumor"]["overall"]["mean_dice"]
    loc = _load("location")["rows"]["primary"]["overall"]["agreement"]["joint"]
    cam = _load("gradcam")["rows"]["layer4_bf16"]["overall"]
    guard = _load("guard")
    t = guard["selection"]["chosen_t"]

    def trio(d: dict, scale: float = 1, nd: int = 3) -> list[float]:
        return [round(scale * d[k], nd) for k in ("point", "lo", "hi")]

    def rate(d: dict) -> list[float]:
        return [d["count"], d["n"], *[round(100 * d[k], 1) for k in ("rate", "ci_lo", "ci_hi")]]

    expected = [
        trio(cls["macro_f1"]),
        trio(cls["tumor_sensitivity"]),
        trio(cls["tumor_specificity"]),
        trio(seg),
        [loc["k_agree"], loc["n"], *trio(loc["share"], 100, 1)],
        trio(cam["cam"]["pointing_strict"], 100, 1),
        trio(cam["baselines"]["centre_point"]["pointing_strict"], 100, 1),
        [t],
        rate(guard["false_warning"]["table"][f"{t:.2f}"]),
        rate(guard["upright_rates_by_true_class"]["orientation_sensitivity_note"]["overall"]),
    ]
    assert [_numbers(v) for v in table["value"]] == expected
    for source in table["source"]:
        assert repo_path(source.split(" → ")[0]).is_file()
    leak = _load("leakage")["leakage_at_0.98"]["overall"]["nn_rule_train_match"]
    assert f"{leak['pct']:.1f}% ({leak['n']}/{leak['denominator']})" in text(at)
