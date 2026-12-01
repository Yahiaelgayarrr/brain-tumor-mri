"""Golden model contract: run the synthetic cases, pin the outputs, compare later runs (P8a.4, Brief C5, D-022).

Why a golden file: the released weights are checked by sha256, but the *code* around them (preprocessing, guards, mask
mapping, the CLI schema) can still drift. The golden file records what the released models answer on generated inputs,
so CI notices a behaviour change that no weight hash would show. Tolerances (D-022 section 4): probabilities atol 1e-3
(allowed 1e-4 to 1e-2), mask Dice >= 0.99 (allowed 0.98 to 1.0); decisions, warnings and guard flags must be
identical. It was generated once on CPU in fp32 (Sub-Director local choice), so another CPU must reproduce it within
these tolerances.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import yaml

from btmri.cli import CliError, error_record, predict_bytes
from btmri.contract.synthetic import GENERATOR_VERSION, MIN_MARGIN, Case
from btmri.inference import rle
from btmri.utils.paths import REPO_ROOT

GOLDEN_SCHEMA = 1
GOLDEN_PATH = REPO_ROOT / "tests" / "golden" / "contract_v1.json"
PROB_ATOL = 1e-3
MIN_DICE = 0.99
# The output of a case is everything the command prints except per-run facts (sha of the PNG file, timings).
SEGMENTATION_MASK_KEYS = ("area_px", "bbox", "mask_rle")  # compared through the Dice, not exactly


def run_case(case: Case, models_dir: str | Path | None = None) -> dict:
    """The ``btmri predict --json --mask-rle`` record of one case (CPU, fp32), or the JSON error object."""
    try:
        return predict_bytes(case.file_bytes(), device="cpu", models_dir=models_dir, mask_rle=True)
    except CliError as exc:
        return error_record(exc.code, str(exc))


def expected_part(record: dict) -> dict:
    """The part of a record that is pinned: no build block, no file hash or size, no timings. An error keeps only its
    code (its message can carry library text)."""
    if "error" in record:
        return {"error": {"code": record["error"]["code"]}}
    keep = {k: v for k, v in record.items() if k not in ("build", "timings_ms", "schema_version", "disclaimer")}
    keep["input"] = {k: v for k, v in record["input"].items() if k not in ("sha256", "size_bytes")}
    return keep


def margins(record: dict) -> dict | None:
    """Distance of every decision to its threshold (None for an error record). Keys: ``decision`` |P(tumor) -
    threshold|, ``rotation_decisions`` the smallest of that over the four rotations, ``uncertainty`` |max probability -
    limit|, ``rotation_delta_p`` |largest rise of P(tumor) under rotation - t|, ``type_gap`` the gap between the two
    best tumor classes (information only: it only matters when the type is shown, and the probabilities are compared
    anyway)."""
    if "error" in record:
        return None
    rot, unc, det = record["guards"]["rotation_consistency"], record["guards"]["uncertainty"], record["decision"]
    tumor_p = sorted((v for k, v in record["probabilities"].items() if k != "no"), reverse=True)
    return {
        "decision": abs(det["p_tumor"] - det["threshold"]),
        "rotation_decisions": min(abs(p - det["threshold"]) for p in rot["p_tumor"]),
        "uncertainty": abs(unc["max_probability"] - unc["limit"]),
        "rotation_delta_p": abs(rot["max_delta_p"] - rot["t"]),
        "type_gap": tumor_p[0] - tumor_p[1],
    }


def decision_margin(m: dict | None) -> float | None:
    """The smallest of the four decision margins (``type_gap`` is information only)."""
    return None if m is None else min(v for k, v in m.items() if k != "type_gap")


def release_files() -> dict[str, str]:
    """{"<run_id>/<file>": sha256} of the released models (configs/models.yaml)."""
    manifest = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    return {f"{m['run_id']}/{f['name']}": f["sha256"] for m in manifest["models"] for f in m["files"]}


def build_golden(cases: tuple[Case, ...], models_dir: str | Path | None, reason: str | None = None) -> dict:
    """Run every case and assemble the golden document. Raises if a decision of a case is closer than ``MIN_MARGIN`` to
    a threshold: such a case would flap between CPUs and must be replaced in ``synthetic.CASES``."""
    import torch
    import torchvision

    hf = yaml.safe_load((REPO_ROOT / "configs" / "models_hf.yaml").read_text())
    out_cases, too_close = [], []
    for case in cases:
        record = run_case(case, models_dir)
        m = margins(record)
        if m is not None and decision_margin(m) < MIN_MARGIN:
            too_close.append(f"{case.name}: {decision_margin(m):.3f}")
        arr = case.pixels()
        out_cases.append(
            {
                "name": case.name,
                "description": case.description,
                "pixel_sha256": case.pixel_sha256(),
                "shape": None if arr is None else list(arr.shape),
                "margins": m,
                "expected": expected_part(record),
            }
        )
    if too_close:
        raise RuntimeError(f"decisions closer than {MIN_MARGIN} to a threshold (replace these cases): {too_close}")
    document = {
        "golden_schema": GOLDEN_SCHEMA,
        "cli_schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "min_margin": MIN_MARGIN,
        "tolerances": {"prob_atol": PROB_ATOL, "min_dice": MIN_DICE},
        "generated_with": {
            "device": "cpu",
            "precision": "fp32",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "models": {"hf_repo": hf["hf_repo"], "hf_revision": hf["hf_revision"], "sha256": release_files()},
        "cases": out_cases,
    }
    if reason:
        document["regenerated_because"] = reason
    return document


def load_golden(path: Path = GOLDEN_PATH) -> dict:
    return json.loads(path.read_text())


# ------------------------------------------------------------------ comparison
def _walk(path: str, want: Any, got: Any, out: dict) -> None:
    """Compare two JSON values: floats within ``PROB_ATOL``, everything else exactly. Fills ``out`` with
    ``max_dev`` (largest float difference) and ``mismatches`` (paths that differ)."""
    if path.startswith("segmentation.") and path.split(".")[1] in SEGMENTATION_MASK_KEYS:
        return
    if isinstance(want, dict) and isinstance(got, dict):
        if set(want) != set(got):
            out["mismatches"].append(f"{path or '/'}: keys {sorted(set(want) ^ set(got))}")
        for k in want.keys() & got.keys():
            _walk(f"{path}.{k}" if path else k, want[k], got[k], out)
    elif isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            out["mismatches"].append(f"{path}: length {len(want)} vs {len(got)}")
        for i, (a, b) in enumerate(zip(want, got)):
            _walk(f"{path}[{i}]", a, b, out)
    elif isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        dev = abs(want - float(got))
        out["max_dev"] = max(out["max_dev"], dev)
        if dev > PROB_ATOL:
            out["mismatches"].append(f"{path}: {want} vs {got} (|diff| {dev:.2e} > {PROB_ATOL})")
    elif want != got or type(want) is not type(got):
        out["mismatches"].append(f"{path}: {want!r} vs {got!r}")


def compare_case(expected: dict, observed: dict) -> dict:
    """{"max_prob_dev", "dice", "mismatches"} of one case. ``dice`` is None when the case has no segmentation block."""
    result: dict = {"max_dev": 0.0, "mismatches": []}
    _walk("", expected, expected_part(observed), result)
    dice = None
    if "segmentation" in expected and "segmentation" in observed:
        dice = rle.dice(
            rle.decode(expected["segmentation"]["mask_rle"]), rle.decode(observed["segmentation"]["mask_rle"])
        )
        if dice < MIN_DICE:
            result["mismatches"].append(f"segmentation mask: Dice {dice:.4f} < {MIN_DICE}")
    return {"max_prob_dev": result["max_dev"], "dice": dice, "mismatches": result["mismatches"]}
