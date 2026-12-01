"""``btmri`` command line: ``about`` and ``predict`` (P8a.4, D-023). Offline, CPU fp32 by default.

Why a CLI: a headless, scriptable way to run the released models, so the container smoke test and the CI model contract
can check the same outputs the app shows. ``predict`` calls ``btmri.inference.predict_with_details``, the code the app
uses; this file only reads the image, picks options and reshapes the result into a versioned JSON record
(``schema_version`` 1). Grad-CAM is computed by the shared pipeline but is not part of the CLI output (out of scope).

Exit status: 0 ok; 2 unusable input; 3 model files missing; 1 any other failure. With ``--json`` a failure still prints
one JSON object ``{"schema_version": 1, "error": {"code", "message"}}`` on stdout, never a traceback alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from btmri.about import build_info, render_text, resolve_models_dir
from btmri.inference import rle
from btmri.inference.models import MODELS_DIR_ENV

CLI_SCHEMA_VERSION = 1
ROTATION_ANGLES = [0, 90, 180, 270]
INPUT_CHECK_CODES = ("no_brain_region", "small_input")
EXIT_OK, EXIT_FAILURE, EXIT_INPUT, EXIT_MODELS = 0, 1, 2, 3
DESCRIPTION = __doc__.split("\n\n")[0]


class CliError(Exception):
    """A failure with a stable ``code`` and exit status, reported as the JSON error object."""

    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code, self.status = code, status


def error_record(code: str, message: str) -> dict:
    return {"schema_version": CLI_SCHEMA_VERSION, "error": {"code": code, "message": message}}


def _build_block(result: dict, info: dict) -> dict:
    """Which build produced this answer: versions, the sha256 of the weights actually loaded, the numerics."""
    return {
        "package_version": info["package_version"],
        "git_sha": info["git_sha"],
        "models": {role: {"run_id": m["run_id"], "sha256": m["sha256"]} for role, m in result["models"].items()},
        "hf_revision": info["hf_revision"],
        "torch": info["torch"],
        "device": result["device"]["type"],
        "precision": result["device"]["precision"],
    }


def _guards_block(result: dict, details: dict) -> dict:
    """Input checks, the 0/90/180/270 consistency check (D-020/A21) and the uncertainty flag."""
    g, setting = details["guard_inputs"], details["guard"]
    p = g["p_tumor_rot"]
    delta = [float(v) - float(p[0]) for v in p]
    codes = {w["code"] for w in result["warnings"]} | {n["code"] for n in result["notes"]}
    return {
        "input_checks": [w for w in result["warnings"] if w["code"] in INPUT_CHECK_CODES],
        "rotation_consistency": {
            "angles_deg": ROTATION_ANGLES,
            "p_tumor": [float(v) for v in p],
            "delta_p": delta,
            "max_delta_p": max(delta[1:]),
            "t": float(setting["threshold"]),
            "tumor": [bool(v) for v in g["decision_rot"]],
            "type": list(g["type_rot"]),
            "missed_tumor_warning": "missed_tumor" in codes,
            "orientation_sensitivity": "orientation_sensitivity" in codes,
        },
        "uncertainty": {
            "max_probability": g["max_prob"],
            "limit": float(setting["uncertainty"]),
            "flag": "uncertain" in codes,
        },
    }


def build_record(result: dict, details: dict, info: dict, data: bytes, mask_rle: bool) -> dict:
    """The versioned ``predict --json`` record from one pipeline result (pure; no model call)."""
    det, cls, seg, loc, plane = (
        result[k] for k in ("detection", "classification", "segmentation", "location", "plane")
    )
    segmentation = {
        "ran": seg["ran"],
        "area_px": seg["area_px"],
        "bbox": seg["bbox"],
        "location": loc["sentence"],
    }
    if mask_rle:
        segmentation["mask_rle"] = rle.encode(seg["mask"] > 0)
    inp = result["input"]
    return {
        "schema_version": CLI_SCHEMA_VERSION,
        "build": _build_block(result, info),
        "input": {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
            "format": inp["format"],
            "mode": inp["mode"],
            "shape": inp["original_shape"],
        },
        "decision": {
            "tumor": det["tumor"],
            "label": "tumor" if det["tumor"] else "no tumor",
            "rule": det["rule"],
            "p_tumor": det["p_tumor"],
            "threshold": det["threshold"],
        },
        "probabilities": cls["probabilities"],
        "type": None
        if cls["type"] is None
        else {"code": cls["type"], "name": cls["type_name"], "probability": cls["type_probability"]},
        "plane": {
            "predicted": plane["predicted"],
            "used": plane["used"],
            "source": "override" if plane["override"] else "auto",
            "probabilities": plane["probabilities"],
        },
        "segmentation": segmentation,
        "guards": _guards_block(result, details),
        "warnings": result["warnings"],
        "notes": result["notes"],
        "timings_ms": result["latency_ms"],
        "disclaimer": result["disclaimer"],
    }


def _without_addresses(message: str) -> str:
    """Library messages can carry a memory address (``<_io.BytesIO object at 0x7f...>``); it changes on every run."""
    return re.sub(r" at 0x[0-9a-fA-F]+", "", message)


def predict_bytes(
    data: bytes,
    plane: str = "auto",
    device: str = "cpu",
    models_dir: str | Path | None = None,
    mask_rle: bool = False,
) -> dict:
    """``btmri predict`` for an image that is already in memory; raises :class:`CliError` (what the command prints as
    JSON)."""
    from btmri.inference import (
        InputError,
        predict_with_details,
    )  # heavy imports (torch, albumentations) only when needed

    if models_dir is not None:
        os.environ[MODELS_DIR_ENV] = str(Path(models_dir).resolve())
    try:
        result, details = predict_with_details(data, plane_override=None if plane == "auto" else plane, device=device)
    except InputError as exc:
        raise CliError("input_error", _without_addresses(str(exc)), EXIT_INPUT) from exc
    except FileNotFoundError as exc:
        raise CliError(
            "models_missing",
            f"model files not found in {resolve_models_dir()}: {exc.filename or exc}. "
            "Download them with: make models MODELS_SOURCE=hf (or python scripts/download_models.py --source hf)",
            EXIT_MODELS,
        ) from exc
    return build_record(result, details, build_info(device=device, verify=False), data, mask_rle)


def predict_path(path: str | Path, **kwargs) -> dict:
    """:func:`predict_bytes` for a file; an unreadable file is an ``input_error``."""
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise CliError(
            "input_error", f"the file could not be read: {Path(path).name}: {exc.strerror or exc}", EXIT_INPUT
        ) from exc
    return predict_bytes(data, **kwargs)


def _text_summary(rec: dict) -> str:
    d, plane, seg = rec["decision"], rec["plane"], rec["segmentation"]
    lines = [
        f"decision: {d['label']} (P(tumor) = {d['p_tumor']:.3f}, threshold {d['threshold']})",
        "probabilities: " + ", ".join(f"{k} {v:.3f}" for k, v in rec["probabilities"].items()),
        f"type: {rec['type']['name'] if rec['type'] else '-'}",
        f"plane: {plane['used']} ({plane['source']})",
        f"location: {seg['location']}  (area {seg['area_px']} px)",
    ]
    lines += [f"{w['severity']}: {w['message']}" for w in rec["warnings"] + rec["notes"]]
    lines.append(rec["disclaimer"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="btmri", description=DESCRIPTION)
    sub = parser.add_subparsers(dest="command", required=True)
    about = sub.add_parser("about", help="what this build is: versions, models, weights check, numerics")
    about.add_argument("--json", action="store_true", help="print the build info as JSON")
    about.add_argument("--models-dir", help=f"folder with the model files (default: ${MODELS_DIR_ENV}, else models/)")
    about.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    pred = sub.add_parser(
        "predict",
        help="run the three released models on one PNG/JPEG slice",
        description="Tumor decision, type, plane, mask area and location sentence, with the D-020 guards. "
        "Grad-CAM is not part of the command line (out of scope; use the app).",
    )
    pred.add_argument("image", help="PNG or JPEG file")
    pred.add_argument("--plane", choices=("auto", "ax", "co", "sa"), default="auto")
    pred.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="default cpu (fp32); cuda uses bf16")
    pred.add_argument("--models-dir", help=f"folder with the model files (default: ${MODELS_DIR_ENV}, else models/)")
    pred.add_argument("--json", action="store_true", help="print one JSON record (schema_version 1)")
    pred.add_argument("--mask-rle", action="store_true", help="add the run-length encoded mask to the JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    as_json = args.json
    try:
        if args.command == "about":
            info = build_info(args.models_dir, args.device)
            print(json.dumps(info, indent=2) if as_json else render_text(info))
            return EXIT_OK
        record = predict_path(
            args.image, plane=args.plane, device=args.device, models_dir=args.models_dir, mask_rle=args.mask_rle
        )
        print(json.dumps(record, indent=2) if as_json else _text_summary(record))
        return EXIT_OK
    except CliError as exc:
        code, message, status = exc.code, str(exc), exc.status
    except Exception as exc:  # noqa: BLE001 - last resort: a JSON error object, not a bare traceback
        code, message, status = "internal_error", f"{type(exc).__name__}: {exc}", EXIT_FAILURE
    if as_json:
        print(json.dumps(error_record(code, message), indent=2))
    else:
        print(f"error ({code}): {message}", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
