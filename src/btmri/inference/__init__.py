"""Inference on one image with the three frozen models (P6; output schema in docs/APP.md).

``btmri.inference.predict`` is the function; the module of the same name is reachable with ``importlib.import_module``.
"""

from btmri.inference.models import load_models
from btmri.inference.predict import (
    DISCLAIMER,
    SCHEMA_VERSION,
    classify_processed,
    classify_rotations,
    predict,
    predict_with_details,
    segment_processed,
)
from btmri.inference.preprocess import InputError, preprocess_upload

__all__ = [
    "DISCLAIMER",
    "SCHEMA_VERSION",
    "InputError",
    "classify_processed",
    "classify_rotations",
    "load_models",
    "predict",
    "predict_with_details",
    "preprocess_upload",
    "segment_processed",
]
