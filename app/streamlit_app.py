"""Streamlit demo: a screen over ``btmri.inference.predict()``. No model, preprocessing or decision logic lives here (P6.3).

Run with ``make app``. Why this layout: the disclaimer comes first on every render and the warnings sit above the answer they
qualify, so nobody reads a result without its limits (D-020).
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from btmri.about import build_info, render_text
from btmri.inference import DISCLAIMER, InputError, load_models, predict
from btmri.inference.app_support import (
    about_facts,
    app_config,
    available_samples,
    class_location_fact,
    leakage_fact,
    sample_path,
)
from btmri.inference.preprocess import ROTATIONS, load_upload
from btmri.inference.render import cam_overlay, mask_overlay

GUIDANCE = "Upload guidance: upright slice in standard radiological orientation; T1 contrast-enhanced MRI; PNG/JPG."
CAM_CAPTION = "Model attention, not a diagnosis."
SIDE_CAVEAT = (
    "Side words describe the image: image left is the patient's right only if the image follows the radiological "
    "display convention. This cannot be checked from the pixels."
)
ORIENTATION_CAVEAT = (
    "Vertical words assume an upright slice (orientation was reviewed on development tumor images). "
    "Rotated or inverted inputs give wrong vertical words."
)
PLANE_NAMES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
CLASS_LABELS = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}
NONE_OPTION = "(none)"
AUTO_PLANE = "auto"
PLANE_OPTIONS = [AUTO_PLANE, *PLANE_NAMES.values()]  # stable values; only the "auto" label depends on the image


@st.cache_resource(show_spinner="Loading the three models…")
def get_models():
    return load_models()


@st.cache_data(show_spinner="Analysing the image…", max_entries=64)
def run_predict(digest: str, rotate: int, plane: str | None, _data: bytes) -> dict:
    """Cached per (file bytes hash, rotate, plane); ``_data`` is left out of the key because ``digest`` stands for it."""
    get_models()
    return predict(_data, rotate=rotate, plane_override=plane)


@st.cache_data(max_entries=16)
def sample_bytes(path: str, pre_rotate: int) -> bytes:
    """The sample file as it is, or (rotated demo) decoded, rotated in memory and re-encoded losslessly as PNG."""
    if not pre_rotate:
        with open(path, "rb") as handle:
            return handle.read()
    buffer = io.BytesIO()
    Image.fromarray(load_upload(path, rotate=pre_rotate).gray).save(buffer, format="PNG")
    return buffer.getvalue()


def header() -> None:
    st.title("Brain tumor MRI: detection, type and location")
    with st.container(border=True):
        st.markdown(f"#### :red[⚠️ {DISCLAIMER}]")
        st.markdown(GUIDANCE)


def sidebar_inputs(cfg: dict) -> tuple[bytes | None, int]:
    """Uploader, sample picker and rotation. An uploaded file takes priority over a picked sample."""
    st.sidebar.header("Input")
    uploaded = st.sidebar.file_uploader("Upload an image", type=["png", "jpg", "jpeg"], key="upload")
    samples = {s["label"]: s for s in available_samples(cfg)}
    picked = NONE_OPTION
    if samples:
        picked = st.sidebar.selectbox("Or pick a sample", [NONE_OPTION, *samples], key="sample")
    else:
        st.sidebar.info("Sample images are not available (data/raw is not on this machine). Upload an image instead.")
    rotate = st.sidebar.selectbox(
        "rotate the image clockwise by", list(ROTATIONS), format_func=lambda d: f"{d}°", key="rotate"
    )
    data = None
    if uploaded is not None:
        data = uploaded.getvalue()
        if picked != NONE_OPTION:
            st.sidebar.caption("The uploaded file is shown; remove it to see the sample.")
    elif picked != NONE_OPTION:
        sample = samples[picked]
        data = sample_bytes(str(sample_path(sample, cfg)), sample["pre_rotate"])
    return data, rotate


def plane_choice(predicted: str) -> str | None:
    """None = use the predicted plane, else the chosen plane code.

    Why the value is written back before the widget is drawn: the browser remembers a selectbox choice by its label text, and
    the "Auto" label changes with the image. Without the write-back it kept the previous image's label, or showed an empty box.
    Setting the value through session state makes Streamlit send the current label to the browser.
    """
    current = st.session_state.get("plane")
    st.session_state["plane"] = current if current in PLANE_OPTIONS else AUTO_PLANE
    auto = f"Auto (predicted: {PLANE_NAMES[predicted]})"
    choice = st.sidebar.selectbox(
        "Slice plane", PLANE_OPTIONS, format_func=lambda v: auto if v == AUTO_PLANE else v, key="plane"
    )
    return {name: code for code, name in PLANE_NAMES.items()}.get(choice)


def show_results(out: dict, gray: np.ndarray, cfg: dict) -> None:
    style = cfg["overlay"]
    for warning in out["warnings"]:  # ① above everything they qualify
        st.warning(warning["message"], icon="⚠️")

    detection, classification = out["detection"], out["classification"]
    st.subheader("Detection")  # ②
    st.markdown(f"**Tumor: {'yes' if detection['tumor'] else 'no'}** · P(tumor) = {detection['p_tumor']:.3f}")

    st.subheader("Tumor type")  # ③
    if detection["tumor"]:
        st.markdown(f"**{classification['type_name']}**")
    else:
        st.markdown("Not applicable (no tumor detected).")
    st.dataframe(
        pd.DataFrame(
            {
                "class": [CLASS_LABELS[c] for c in classification["probabilities"]],
                "calibrated probability": [f"{p:.3f}" for p in classification["probabilities"].values()],
            }
        ),
        hide_index=True,
    )

    st.subheader("Tumor region")  # ④
    segmentation = out["segmentation"]
    if segmentation["bbox"] is None:
        st.markdown(out["location"]["sentence"] if not detection["tumor"] else "No tumor region found.")
        st.image(gray, caption="Image as analysed", width=450)
    else:
        left, right = st.columns(2)
        left.image(gray, caption="Image as analysed", width="stretch")
        right.image(
            mask_overlay(
                gray,
                segmentation["mask"],
                segmentation["bbox"],
                style["mask_color"],
                style["mask_alpha"],
                style["box_color"],
            ),
            caption="Predicted mask and bounding box",
            width="stretch",
        )

    st.subheader("Location")  # ⑤
    location = out["location"]
    if segmentation["bbox"] is None:
        st.markdown("Not applicable: there is no tumor region to describe.")
    else:
        st.markdown(location["sentence"])
        st.caption(SIDE_CAVEAT)
        st.caption(ORIENTATION_CAVEAT)
        if classification["type"] == "gl" and location["available"]:
            fact = class_location_fact(cfg, "gl")
            st.caption(
                f"For glioma, the location words (side, centrality, vertical) matched those from the radiologist's "
                f"mask in {fact.value} of internal-test images. Source: {fact.source}"
            )

    st.subheader("Grad-CAM")  # ⑥
    cam = out["gradcam"]
    st.image(cam_overlay(gray, cam["map"], style["cam_colormap"], style["cam_alpha"]), caption=CAM_CAPTION, width=450)
    if cam["all_zero"]:
        st.caption("The attention map is empty for this image.")
    st.caption(
        f"Explains the class '{CLASS_LABELS[cam['target_class']]}'. Coarse {cam['map_size']}×{cam['map_size']} map: "
        "for pituitary and small tumors it often does no better than pointing at the brain centre."
    )

    for note in out["notes"]:  # ⑦ quiet, below the results
        st.info(note["message"])

    with st.expander("Model details"):  # ⑧
        st.dataframe(
            pd.DataFrame(
                [
                    {"model": name, "run ID": m["run_id"], "sha256 (short)": m["sha256"][:12]}
                    for name, m in out["models"].items()
                ]
            ),
            hide_index=True,
        )
        device = out["device"]
        batch = ", ".join(f"{k} {v}" for k, v in device["batch"].items())
        st.markdown(f"Device: {device['type']} · precision: {device['precision']} · batch mode: {batch}")
        st.markdown("Latency of this result (ms; model loading excluded):")
        st.dataframe(
            pd.DataFrame({"stage": list(out["latency_ms"]), "ms": [f"{v:.0f}" for v in out["latency_ms"].values()]}),
            hide_index=True,
        )


def about(cfg: dict) -> None:
    with st.expander("About the model"):
        facts = about_facts(cfg)
        st.markdown("Point estimates with 95% confidence intervals where available. Each row names its source file.")
        st.table(
            pd.DataFrame(
                [{"group": f.group, "measure": f.label, "value": f.value, "source": f.source} for f in facts]
            ).set_index("group")
        )
        leak = leakage_fact(cfg)
        st.markdown(f"""**Limitations**
- Official split leakage: {leak.value} of the official test images have a near-duplicate in the official train set, so the
  internal grouped hold-out is the headline. Source: {leak.source}
- CT images were found in BRISC.
- Image resolution differs between classes (a "resolution fingerprint" a model can exploit).
- Orientation cue: no-tumor images are often rotated or inverted and the classifier uses this. Tumor-only measures
  (sensitivity, segmentation, location, Grad-CAM) are not expected to depend on the orientation cue; no-tumor specificity
  and overall accuracy may be helped by it.
- Precision sensitivity: the arithmetic (GPU or CPU, batch shape) can change the answer for borderline images.
- 2D slices only.
- No lobe names: location is relative to the brain outline in the slice.
- Tilted slices were not tested.
- Not externally validated.""")


@st.cache_data(show_spinner=False)
def cached_build_info() -> dict:
    """``build_info()`` once: it hashes the weight files, which should not repeat on every click. The device is the one
    ``load_models()`` picks (the config's "auto"), and no model is loaded for this."""
    return build_info(device=None, verify=True)


def about_build() -> None:
    """P8a.4: the same function as ``btmri about``."""
    with st.expander("About this build"):
        st.code(render_text(cached_build_info()), language=None)


def main() -> None:
    st.set_page_config(page_title="Brain tumor MRI demo", page_icon="🧠", layout="centered")
    header()
    cfg = app_config()
    data, rotate = sidebar_inputs(cfg)
    if data is None:
        st.info("Upload an image or pick a sample in the sidebar.")
    else:
        try:
            digest = hashlib.sha256(data).hexdigest()
            out = run_predict(digest, rotate, None, data)
            override = plane_choice(out["plane"]["predicted"])
            if override is not None:
                out = run_predict(digest, rotate, override, data)
            show_results(out, load_upload(data, rotate).gray, cfg)
        except InputError as exc:
            st.error(str(exc))
    about(cfg)
    about_build()


main()
