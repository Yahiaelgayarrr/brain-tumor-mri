"""Shape check of the ``btmri predict --json`` record (schema_version 1), without an extra library.

Why hand-written: ``jsonschema`` is not an allowed library, and the record is small. The check names the first path
that is wrong, so a contract failure says what changed.
"""

from __future__ import annotations

Number = (int, float)
SPEC_PROBS = {"gl": Number, "me": Number, "pi": Number, "no": Number}
SPEC_ERROR = {"schema_version": int, "error": {"code": str, "message": str}}
SPEC_RECORD = {
    "schema_version": int,
    "build": {
        "package_version": str,
        "git_sha": str,
        "models": {
            "classifier": {"run_id": str, "sha256": str},
            "plane": {"run_id": str, "sha256": str},
            "segmenter": {"run_id": str, "sha256": str},
        },
        "hf_revision": str,
        "torch": str,
        "device": str,
        "precision": str,
    },
    "input": {"sha256": str, "size_bytes": int, "format": (str, type(None)), "mode": (str, type(None)), "shape": list},
    "decision": {"tumor": bool, "label": str, "rule": str, "p_tumor": Number, "threshold": Number},
    "probabilities": SPEC_PROBS,
    "type": (dict, type(None)),
    "plane": {
        "predicted": str,
        "used": str,
        "source": str,
        "probabilities": {"ax": Number, "co": Number, "sa": Number},
    },
    "segmentation": {"ran": bool, "area_px": int, "bbox": (list, type(None)), "location": str},
    "guards": {
        "input_checks": list,
        "rotation_consistency": {
            "angles_deg": list,
            "p_tumor": list,
            "delta_p": list,
            "max_delta_p": Number,
            "t": Number,
            "tumor": list,
            "type": list,
            "missed_tumor_warning": bool,
            "orientation_sensitivity": bool,
        },
        "uncertainty": {"max_probability": Number, "limit": Number, "flag": bool},
    },
    "warnings": list,
    "notes": list,
    "timings_ms": dict,
    "disclaimer": str,
}


def _check(path: str, spec, value, problems: list[str]) -> None:
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            problems.append(f"{path or '/'}: expected an object")
            return
        for key, sub in spec.items():
            if key not in value:
                problems.append(f"{path}.{key}: missing")
            else:
                _check(f"{path}.{key}" if path else key, sub, value[key], problems)
        return
    ok = isinstance(value, spec) and not (isinstance(value, bool) and spec in (int, Number))
    if not ok:
        problems.append(f"{path}: expected {spec}, got {type(value).__name__}")


def validate_record(record: dict, mask_rle: bool = False) -> list[str]:
    """Problems of one record (an empty list = valid). An error object is valid only as ``SPEC_ERROR``."""
    problems: list[str] = []
    if "error" in record:
        _check("", SPEC_ERROR, record, problems)
        return problems
    _check("", SPEC_RECORD, record, problems)
    if problems:
        return problems
    rot = record["guards"]["rotation_consistency"]
    if rot["angles_deg"] != [0, 90, 180, 270] or not all(
        len(rot[k]) == 4 for k in ("p_tumor", "delta_p", "tumor", "type")
    ):
        problems.append("guards.rotation_consistency: expected values for the four angles 0, 90, 180, 270")
    if record["schema_version"] != 1:
        problems.append(f"schema_version: expected 1, got {record['schema_version']}")
    if mask_rle != ("mask_rle" in record["segmentation"]):
        problems.append("segmentation.mask_rle: present only when --mask-rle is given")
    return problems
