"""K11 "science unchanged": copy the result of the P7 R4 validation comparison into the P8a metrics (P8a.7).

Why: the comparison itself is the committed P7 method and is not re-implemented here. It is run first::

    python scripts/download_models.py --dest models --verify-only
    python -m btmri.report.repro_weights --val-only      # fold-0 validation only; writes into logs/p7_r4_preds/

This script reads the record of that run and writes ``reports/metrics/p8a_k11_parity.json`` plus the ``p8a7_k11_*``
keys of ``p8a_engineering.json``. The K11 rule is stricter than R4's tolerance: **exact** equality, no differing value
and max |delta| 0. A run that does not meet it is written with ``pass: false`` and a non-zero exit status.

    python scripts/ci/collect_p8a7_k11.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchvision
import yaml
from collect_test_tiers import OUT as ENGINEERING
from collect_test_tiers import merge

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json
from btmri.utils.paths import LOGS, METRICS, MODELS, REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-REP-002"
SOURCE = LOGS / "p7_r4_preds" / "p7_repro_weights.json"
K11 = METRICS / "p8a_k11_parity.json"
COMMAND = "python -m btmri.report.repro_weights --val-only"
RUN_IDS = {"classifier": "P3-CLS-006", "plane": "P3-PLN-002", "segmenter": "P4-SEG-005", "gradcam": "P3-CLS-006"}
EXPECTED = {
    "classifier": ("val", "val_a15"),
    "plane": ("val",),
    "segmenter": ("val",),
    "gradcam": ("val",),
}


def one_comparison(section: str, result: dict) -> dict:
    """``n``, the largest absolute difference and the number of differences of one R4 comparison.

    A float column contributes through its maximum only: a maximum of 0 means that every value is equal, and any larger
    maximum counts as (at least) one difference.
    """
    if section == "segmenter":
        masks = [result[k] for k in ("masks", "counterfactual_masks") if k in result]
        max_abs = float(result["max_abs_diff_numeric_columns"])
        n_diff = int(result["n_differ_other_columns"]) + sum(m["n"] - m["n_identical"] for m in masks)
        extra = {"n_masks_identical": result["masks"]["n_identical"]}
    elif section == "gradcam":
        maps = result["maps"].values()
        max_abs = max(float(result["max_abs_diff"]), float(result["max_abs_diff_p_tumor"]))
        n_diff = sum(result["n_differ_stored_labels"].values()) + sum(m["n"] - m["n_identical"] for m in maps)
        extra = {"n_maps_compared": len(result["maps"])}
    else:
        max_abs = max(
            float(result["max_abs_dp"]),
            float(result["max_abs_dlogit"]),
            float(result["max_abs_diff_other_numeric"]),
        )
        n_diff = int(sum(result["n_differ_per_column"].values()))
        extra = {"n_argmax_equal": result["n_argmax_equal"]}
    n_diff += int(max_abs > 0 and n_diff == 0)
    return {
        "n": int(result["n"]),
        "max_abs_diff": max_abs,
        "n_differences": int(n_diff),
        "verdict": result["verdict"],
        "saved_file": result["saved_file"],
        **extra,
    }


def summarize(record: dict, weights: dict[str, str]) -> dict:
    """The K11 block of one val-only R4 record. ``weights``: run id -> sha256 of its ``best.pt``."""
    source = record["metrics"]
    models, rows = {}, []
    for section, splits in EXPECTED.items():
        found = tuple(source.get(section, {}))
        if found != splits:
            raise ValueError(f"{section}: expected the comparisons {splits}, the record has {found}")
        comparisons = {s: one_comparison(section, source[section][s]) for s in splits}
        rows += comparisons.values()
        run_id = RUN_IDS[section]
        models[section] = {"run_id": run_id, "weights_sha256": weights[run_id], "comparisons": comparisons}
    exact = sum(r["verdict"] == "EXACT" and r["n_differences"] == 0 and r["max_abs_diff"] == 0 for r in rows)
    read_other = bool(source["test_sets_read"])
    return {
        "label": "reproduction",
        "method": "P7 R4 (btmri.report.repro_weights), validation comparisons only",
        "command": COMMAND,
        "data": "fold-0 validation",
        "test_sets_read": read_other,
        "label_metrics_computed": bool(source["label_metrics_computed"]),
        "git_sha": source["git_at_start"]["hash"],
        "git_dirty": bool(source["git_at_start"]["dirty"]),
        "amp_dtype": source["amp_dtype"],
        "wall_seconds": source["wall_seconds"],
        "models": models,
        "n_comparisons": len(rows),
        "n_exact": exact,
        "max_abs_diff": max(r["max_abs_diff"] for r in rows),
        "n_differences": sum(r["n_differences"] for r in rows),
        "pass": exact == len(rows) and not read_other,
    }


def released_weights() -> dict[str, str]:
    """run id -> sha256 of ``best.pt`` on disk, which must equal ``configs/models.yaml``."""
    manifest = yaml.safe_load(repo_path("configs/models.yaml").read_text())
    out = {}
    for model in manifest["models"]:
        expected = next(f["sha256"] for f in model["files"] if f["name"] == "best.pt")
        actual = sha256_file(MODELS / model["run_id"] / "best.pt")
        if actual != expected:
            raise RuntimeError(f"{model['run_id']}: best.pt does not match configs/models.yaml")
        out[model["run_id"]] = actual
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE, help="record of the val-only R4 run")
    args = parser.parse_args(argv)
    git_hash, dirty = git_state()  # before anything is written
    if dirty:
        raise RuntimeError("collected on a clean tree only")
    record = json.loads(args.source.read_text(encoding="utf-8"))
    block = summarize(record, released_weights())
    block |= {
        "run_at": record["timestamp"],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(0),
    }
    if block["torch"] != record["env"]["torch"]:
        raise RuntimeError("the environment changed between the comparison and this collection")
    cfg = {"seed": 42, "paths": load_config(repo_path("configs/audit.yaml"))["paths"], "command": COMMAND}
    artifacts = [str(K11.relative_to(REPO_ROOT))]
    write_metrics_json(
        K11, run_id=RUN_ID, phase="8a", task="REP", cfg=cfg, metrics=block, artifacts=artifacts, split="fold-0 val"
    )
    updates = {
        "p8a7_k11_parity": {
            "source": artifacts[0],
            **{k: block[k] for k in ("git_sha", "torch", "device", "gpu", "n_comparisons", "n_exact")},
            **{k: block[k] for k in ("max_abs_diff", "n_differences", "pass", "test_sets_read")},
            "n_images": {
                f"{name}.{split}": c["n"]
                for name, model in block["models"].items()
                for split, c in model["comparisons"].items()
            },
        }
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    write_metrics_json(
        ENGINEERING,
        run_id=RUN_ID,
        phase="8a",
        task="REP",
        cfg=load_config(repo_path("configs/audit.yaml")),
        metrics=merge(ENGINEERING, updates, provenance),
        artifacts=[str(ENGINEERING.relative_to(REPO_ROOT)), artifacts[0]],
    )
    print(json.dumps({k: block[k] for k in ("n_comparisons", "n_exact", "max_abs_diff", "n_differences", "pass")}))
    return 0 if block["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
