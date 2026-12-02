"""K12: the container's CPU answers on the fold-0 validation images against the documented P6 CPU-fp32 behaviour.

Why: the app warns that CPU (fp32) can answer differently from the reported GPU (bf16) runs (D-021/A22), with counts
from P6. The published artifact is a CPU container, so the same counts should come out of it. Validation only, nothing
is chosen or tuned, no label is used: the comparison is container decision against the saved GPU decision.

The images are copied into ``logs/p8a/k12_val/`` first, so the container (``--network none``, hardened flags, the folder
mounted read-only at /data) can see these files and nothing else. Inside, one process calls the CLI's own entry function
``btmri.cli.main(["predict", FILE, "--json"])`` per image, so the three models load once. The images whose decision
differs are then run again as a separate ``btmri predict`` command each, which must give the identical record.

    python scripts/ci/k12_container_cpu.py --image btmri:local
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from btmri.inference.parity import prob_stats, val_rows, with_decisions
from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json
from btmri.utils.paths import LOGS, METRICS, REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-REP-004"
OUT = METRICS / "p8a_k12_container_cpu.json"
CONFIG = "configs/p6_inference.yaml"
WORK = LOGS / "p8a" / "k12_val"
FLAGS = ["--network", "none", "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL"]
FLAGS += ["--security-opt", "no-new-privileges"]
CLASSES = ("gl", "me", "pi", "no")  # order of the released classifier (configs/p6_inference.yaml, saved predictions)
DOCUMENTED_KEYS = ("n", "n_decision_agree", "n_tumor_vs_no_tumor_flips", "n_argmax_agree")
DRIVER = """
import contextlib, io, json, pathlib, sys
from btmri.cli import main
for path in sorted(pathlib.Path("/data").glob("*.jpg")):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        status = main(["predict", str(path), "--json"])
    record = json.loads(out.getvalue())
    sys.stdout.write(json.dumps({"image_id": path.name, "status": status, "record": record}) + "\\n")
    sys.stdout.flush()
"""


def docker(*args: str) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {done.stderr.strip()[-2000:]}")
    return done.stdout


def prepare(cfg: dict) -> pd.DataFrame:
    """Copy the fold-0 validation raw files (and only them) into ``WORK``; returns their metadata rows."""
    meta = val_rows(cfg)  # asserts: dev rows of the validation fold, nothing held out or excluded
    raw_dir = repo_path(cfg["parity"]["raw_dir"])
    if WORK.exists():
        shutil.rmtree(WORK)  # this script's own folder under logs/
    WORK.mkdir(parents=True)
    WORK.chmod(0o755)
    for row in meta.itertuples():
        target = WORK / row.basename
        shutil.copyfile(raw_dir / row.rel_path, target)
        target.chmod(0o644)  # the container user is 1000
    return meta


def run_container(image: str, command: list[str]) -> str:
    return docker("run", "--rm", *FLAGS, "-v", f"{WORK}:/data:ro", image, *command)


def decision_of(record: dict) -> str:
    """The A15 decision of one CLI record: the tumor type, or "no"."""
    return record["type"]["code"] if record["decision"]["tumor"] else "no"


def compare(records: dict[str, dict], reference: pd.DataFrame, documented: dict, threshold: float) -> dict:
    """Container records against the saved GPU predictions, with P6's own statistics functions."""
    names = reference["image_id"].tolist()
    if sorted(records) != sorted(names):
        raise ValueError("the container did not answer for exactly the reference images")
    probs = np.array([[records[n]["probabilities"][c] for c in CLASSES] for n in names])
    ref = reference[[f"prob_{c}" for c in CLASSES]].to_numpy(float)
    ref_decision = reference["pred_threshold"].to_numpy()
    model = SimpleNamespace(class_order=list(CLASSES), threshold=threshold, no_idx=CLASSES.index("no"))
    stats = with_decisions(prob_stats(probs, ref, documented["tolerance"]), probs, ref_decision, model)
    cli = np.array([decision_of(records[n]) for n in names])
    differing = [
        {"image_id": n, "container": str(got), "gpu_reference": str(want), "max_reference_prob": float(p.max())}
        for n, got, want, p in zip(names, cli, ref_decision, ref)
        if got != want
    ]
    if len(names) - len(differing) != stats["n_decision_agree"]:
        raise ValueError("the CLI decisions and the decisions of the probabilities disagree")
    counts = {k: stats[k] for k in DOCUMENTED_KEYS}
    expected = {k: documented[k] for k in DOCUMENTED_KEYS}
    return {
        "container_vs_gpu_reference": stats,
        "documented_p6_cpu_fp32": documented,
        "difference_in_max_abs_dp": abs(stats["max_abs_dp"] - documented["max_abs_dp"]),
        "differing_decisions": differing,
        "counts_match_documented": counts == expected,
    }


def documented_numbers(cfg: dict) -> dict:
    record = json.loads((METRICS / "p6_parity.json").read_text())["metrics"]
    row = record["diagnostics"]["classifier"]["cpu_fp32_batch1"]
    keys = (*DOCUMENTED_KEYS, "max_abs_dp", "p99_abs_dp", "median_abs_dp")
    return {**{k: row[k] for k in keys}, "tolerance": cfg["parity"]["prob_tolerance"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    args = parser.parse_args(argv)
    git_hash, dirty = git_state()
    if dirty:
        raise RuntimeError("measured on a clean tree only")
    cfg = load_config(repo_path(CONFIG))
    meta = prepare(cfg)
    reference = pd.read_parquet(repo_path(cfg["parity"]["reference"]["cls_calibrated"]))
    inspect = json.loads(docker("image", "inspect", args.image))[0]
    about = json.loads(run_container(args.image, ["btmri", "about", "--json"]))

    print(f"k12: {len(meta)} validation images, one container process (about 20-40 minutes on CPU)", flush=True)
    began = time.monotonic()
    lines = run_container(args.image, ["python", "-c", DRIVER]).splitlines()
    wall = round(time.monotonic() - began, 1)
    answers = [json.loads(line) for line in lines if line.startswith("{")]
    failed = [a["image_id"] for a in answers if a["status"] != 0]
    if failed:
        raise RuntimeError(f"the CLI failed on {len(failed)} images, first {failed[0]}")
    records = {a["image_id"]: a["record"] for a in answers}
    wrong = [n for n, r in records.items() if r["input"]["sha256"] != sha256_file(WORK / n)]
    if wrong or any(r["build"]["device"] != "cpu" for r in records.values()):
        raise RuntimeError("the records do not describe CPU runs on the mounted files")

    thresholds = {r["decision"]["threshold"] for r in records.values()}
    if len(thresholds) != 1:
        raise RuntimeError("more than one decision threshold")
    block = compare(records, reference, documented_numbers(cfg), thresholds.pop())

    again = []
    for row in block["differing_decisions"]:
        single = json.loads(run_container(args.image, ["btmri", "predict", f"/data/{row['image_id']}", "--json"]))
        same = single["probabilities"] == records[row["image_id"]]["probabilities"]
        again.append(same and decision_of(single) == row["container"])
    block |= {
        "label": "reproduction",
        "data": "fold-0 validation",
        "reference": cfg["parity"]["reference"]["cls_calibrated"],
        "image": args.image,
        "image_id": inspect["Id"],
        "image_revision": inspect["Config"]["Labels"]["org.opencontainers.image.revision"],
        "image_version": inspect["Config"]["Labels"]["org.opencontainers.image.version"],
        "docker_run_flags": " ".join(FLAGS) + " -v <validation images>:/data:ro",
        "models_sha256": {
            m["role"]: next(f["sha256"] for f in m["files"] if f["name"] == "best.pt") for m in about["models"]
        },
        "torch": about["torch"],
        "n_images": len(records),
        "separate_cli_runs": {"n": len(again), "n_identical": int(sum(again))},
        "wall_seconds": wall,
    }
    write_metrics_json(
        OUT,
        run_id=RUN_ID,
        phase="8a",
        task="REP",
        cfg={"seed": 42, "paths": cfg["paths"], "image": args.image, "provenance_commit": git_hash},
        metrics=block,
        artifacts=[str(OUT.relative_to(REPO_ROOT))],
        split="fold-0 val",
    )
    keys = ("container_vs_gpu_reference", "counts_match_documented", "separate_cli_runs")
    print(json.dumps({k: block[k] for k in keys}, indent=2))
    return 0 if block["counts_match_documented"] and all(again) else 1


if __name__ == "__main__":
    raise SystemExit(main())
