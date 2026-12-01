"""P6-APP-003: latency of ``predict()`` and the check of the released model files. Inference only, fold-0 validation images.

``python -m btmri.inference.latency --config configs/p6_inference.yaml --release-dir <folder filled by make models>``

1. Release check: ``predict()`` with the models loaded from ``--release-dir`` and from ``models/`` must give identical
   probabilities and masks; while the release folder is loaded and run, no file under ``models/`` may be opened.
2. Latency on GPU (bf16, A22 evaluated-batch mode) and CPU (fp32): wall time per image and per stage, after warm-up calls.
3. Model-load time, each measurement in a new process. The operating system's file cache is not emptied.
Information only: CPU and GPU decisions on the same images are compared. Nothing is tuned.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from btmri.inference.models import load_models
from btmri.inference.parity import allowed_images, evenly_spaced, fixed_names, val_rows
from btmri.inference.predict import predict
from btmri.inference.preprocess import DEFAULT_CONFIG
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.xai import model_io

LOAD_SNIPPET = (
    "import sys, time\n"
    "from btmri.inference.models import load_models\n"
    "start = time.perf_counter()\n"
    "load_models(sys.argv[1], sys.argv[2])\n"
    "print((time.perf_counter() - start) * 1000.0)\n"
)


def summary(values: list[float]) -> dict:
    """median / p90 / min / max of a list of milliseconds (p90: linear interpolation)."""
    a = np.asarray(values, float)
    return {
        "median": float(np.median(a)),
        "p90": float(np.quantile(a, 0.9)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def compare_outputs(a: dict, b: dict) -> dict:
    """Largest probability difference and mask equality between two ``predict()`` results."""
    dp = [
        abs(a[block]["probabilities"][c] - b[block]["probabilities"][c])
        for block in ("classification", "plane")
        for c in a[block]["probabilities"]
    ]
    return {
        "max_abs_dp": float(max(dp)),
        "masks_equal": bool(
            all(np.array_equal(a["segmentation"][k], b["segmentation"][k]) for k in ("mask", "mask_processed"))
        ),
        "decision_equal": a["classification"]["decision"] == b["classification"]["decision"],
        "max_abs_gradcam_diff": float(np.abs(a["gradcam"]["map"] - b["gradcam"]["map"]).max()),
    }


def release_check(paths: list[Path], names: list[str], release_dir: Path, config_path: str) -> dict:
    """The same images through the downloaded models and through models/, on the default device."""
    cfg = load_config(repo_path(config_path))
    local_root = os.path.realpath(repo_path(cfg["paths"]["models_dir"])) + os.sep
    if os.path.realpath(release_dir) + os.sep == local_root:
        raise ValueError("--release-dir must not be the models folder itself")
    cfg["paths"]["models_dir"] = str(release_dir.resolve())
    opened_local: set[str] = set()
    watching = {"on": True}

    def hook(event: str, args: tuple) -> None:
        if watching["on"] and event == "open" and isinstance(args[0], (str, os.PathLike)):
            real = os.path.realpath(args[0])
            if real.startswith(local_root):
                opened_local.add(real)

    sys.addaudithook(hook)
    with tempfile.TemporaryDirectory() as tmp:
        override = Path(tmp) / "inference_release.yaml"
        override.write_text(yaml.safe_dump(cfg))
        released = [predict(p, config_path=override) for p in paths]
    watching["on"] = False
    if opened_local:
        raise RuntimeError(f"the release run opened files under models/: {sorted(opened_local)}")
    local = [predict(p, config_path=config_path) for p in paths]
    rows = [{"image_id": n, **compare_outputs(r, loc)} for n, r, loc in zip(names, released, local)]
    return {
        "release_dir": str(release_dir),
        "n_images": len(rows),
        "device": released[0]["device"]["type"],
        "n_files_opened_under_models_during_release_run": len(opened_local),
        "sha256": {k: v["sha256"] for k, v in released[0]["models"].items()},
        "images": rows,
        "max_abs_dp": max(r["max_abs_dp"] for r in rows),
        "all_masks_equal": all(r["masks_equal"] for r in rows),
        "pass": bool(all(r["max_abs_dp"] == 0 and r["masks_equal"] for r in rows)),
    }


def timed_pass(paths: list[Path], device: str, warmup: int, config_path: str) -> tuple[dict, list[dict]]:
    """Wall time of each warm ``predict()`` call (decoding included, model loading excluded) and the per-stage times."""
    load_models(device, config_path)
    for path in paths[:warmup]:
        predict(path, device=device, config_path=config_path)
    wall, outputs = [], []
    for i, path in enumerate(paths):
        start = time.perf_counter()
        outputs.append(predict(path, device=device, config_path=config_path))
        wall.append((time.perf_counter() - start) * 1000.0)
        if i == 0:
            print(f"{device}: ETA about {wall[0] * len(paths) / 1000:.0f} s", flush=True)
    stages = {k: summary([o["latency_ms"][k] for o in outputs]) for k in outputs[0]["latency_ms"]}
    first = outputs[0]["device"]
    return {
        "precision": first["precision"],
        "batch": first["batch"],
        "n_images": len(paths),
        "warmup_calls": warmup,
        "wall_ms_per_image": summary(wall),
        "stage_ms": stages,
        "n_tumor_decisions": int(sum(o["detection"]["tumor"] for o in outputs)),
    }, outputs


def cold_load(device: str, config_path: str, repeats: int) -> dict:
    """``load_models`` timed in new processes (imports not counted)."""
    times = []
    for _ in range(repeats):
        done = subprocess.run(
            [sys.executable, "-c", LOAD_SNIPPET, device, config_path],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_path(""),
        )
        times.append(float(done.stdout.strip().splitlines()[-1]))
    return {"repeats": repeats, "ms": times, "median_ms": float(np.median(times)), "os_file_cache_emptied": False}


def agreement(names: list[str], gpu: list[dict], cpu: list[dict]) -> dict:
    """Information only (A22): do CPU and GPU give the same answer on these images?"""
    rows = [{"image_id": n, **compare_outputs(g, c)} for n, g, c in zip(names, gpu, cpu)]
    return {
        "n": len(rows),
        "n_decision_agree": int(sum(r["decision_equal"] for r in rows)),
        "n_plane_agree": int(sum(g["plane"]["predicted"] == c["plane"]["predicted"] for g, c in zip(gpu, cpu))),
        "n_masks_identical": int(sum(r["masks_equal"] for r in rows)),
        "max_abs_dp": max(r["max_abs_dp"] for r in rows),
    }


def cpu_info() -> dict:
    model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        model = next(
            (ln.split(":", 1)[1].strip() for ln in cpuinfo.read_text().splitlines() if ln.startswith("model name")),
            model,
        )
    return {
        "model": model,
        "logical_cpus": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
    }


def run(cfg: dict, release_dir: Path, config_path: str) -> dict:
    lc = cfg["latency"]
    if not torch.cuda.is_available():
        raise RuntimeError("this run reports GPU latency and needs CUDA")
    meta = val_rows(cfg)  # asserts: dev, fold 0, on neither held-out list
    names = fixed_names(meta, cfg)
    paths = [repo_path(cfg["parity"]["raw_dir"]) / meta.at[n, "rel_path"] for n in names]
    with model_io.val_only_guard(allowed_images(meta)):
        picked = evenly_spaced(len(names), lc["release_check_n"])
        check = release_check([paths[i] for i in picked], [names[i] for i in picked], release_dir, config_path)
        gpu, gpu_out = timed_pass(paths, "cuda", lc["warmup_calls"], config_path)
        cpu, cpu_out = timed_pass(paths, "cpu", lc["warmup_calls"], config_path)
    for block, device in ((gpu, "cuda"), (cpu, "cpu")):
        block["cold_model_load"] = cold_load(device, config_path, lc["cold_load_repeats"])
    return {
        "fold": cfg["parity"]["fold"],
        "inference_only": True,
        "n_images": len(names),
        "image_ids": names,
        "gpu": {"name": torch.cuda.get_device_name(0), **gpu},
        "cpu": {**cpu_info(), **cpu},
        "cpu_vs_gpu_information_only": agreement(names, gpu_out, cpu_out),
        "release_check": check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--release-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(repo_path(args.config))
    metrics = run(cfg, args.release_dir, str(args.config))
    out = cfg["latency"]["metrics_json"]
    write_metrics_json(
        repo_path(out),
        run_id=cfg["latency"]["run_id"],
        phase=6,
        task="APP",
        cfg=cfg,
        metrics=metrics,
        artifacts=[out],
        split=f"dev fold-{metrics['fold']} validation",
    )
    print(f"wrote {out}")
    if not metrics["release_check"]["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
