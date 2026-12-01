"""Environment check: ``python -m btmri.utils.env_check`` -> reports/metrics/env_check.json (run P0-ENV-001; other runs: --run-id/--out)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Callable

import torch

from btmri.utils.paths import METRICS, REPO_ROOT
from btmri.utils.run_meta import build_run_record, save_run_record
from btmri.utils.seed import set_seed

LIBS = [
    "torch",
    "torchvision",
    "timm",
    "segmentation-models-pytorch",
    "albumentations",
    "grad-cam",
    "opencv-python-headless",
    "scikit-learn",
    "imbalanced-learn",
    "numpy",
    "pandas",
    "pyarrow",
    "matplotlib",
    "seaborn",
    "scipy",
    "pyyaml",
    "tqdm",
    "pytest",
    "streamlit",
    "pillow",
    "kaggle",
]


def _amp_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _run(name: str, fn: Callable[[], dict]) -> dict:
    """Run one check; a failure is recorded, never raised (the run continues)."""
    try:
        res = fn()
        return {"pass": True, "message": "ok", **res}
    except Exception as e:  # noqa: BLE001 - record every failure
        return {"pass": False, "message": f"{type(e).__name__}: {e}"}


def _timed_matmul(dtype_ctx: bool) -> float:
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    for _ in range(2):  # warm-up
        (a @ b)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        if dtype_ctx:
            with torch.autocast("cuda", dtype=_amp_dtype()):
                c = a @ b
        else:
            c = a @ b
    torch.cuda.synchronize()
    assert torch.isfinite(c).all()
    return (time.perf_counter() - t) / 10 * 1000


def check_matmul() -> dict:
    return {"fp32_ms": _timed_matmul(False), "autocast_ms": _timed_matmul(True), "autocast_dtype": str(_amp_dtype())}


def _fwd_bwd(model: torch.nn.Module, batch: int, out_check: Callable | None = None) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = model.cuda().train()
    x = torch.randn(batch, 3, 256, 256, device="cuda")
    t = time.perf_counter()
    with torch.autocast("cuda", dtype=_amp_dtype()):
        y = model(x)
        loss = y.float().mean()
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**20
    assert torch.isfinite(loss).item()
    res = {
        "batch": batch,
        "output_shape": list(y.shape),
        "peak_vram_mib": round(peak, 1),
        "step_s": round(time.perf_counter() - t, 3),
    }
    del model, x, y, loss
    torch.cuda.empty_cache()
    return res


def check_timm(name: str) -> dict:
    import timm

    return _fwd_bwd(timm.create_model(name, pretrained=True, num_classes=4), 32)


def check_smp() -> dict:
    import segmentation_models_pytorch as smp

    return _fwd_bwd(smp.Unet("resnet34", encoder_weights="imagenet", classes=1), 8)


def check_albu() -> dict:
    import albumentations as A
    import numpy as np

    img = np.zeros((256, 256, 3), np.uint8)
    mask = np.zeros((256, 256), np.uint8)
    img[50:100, 60:120] = 200
    mask[50:100, 60:120] = 1
    aug = A.Compose([A.HorizontalFlip(p=1.0), A.Affine(rotate=(15, 15), p=1.0)])
    out = aug(image=img, mask=mask)
    # same geometry: bright image pixels and mask pixels must coincide (allow edge interpolation)
    bright = out["image"][..., 0] > 100
    m = out["mask"] > 0
    overlap = float((bright & m).sum() / max(1, (bright | m).sum()))
    assert out["image"].shape == img.shape and out["mask"].shape == mask.shape
    assert overlap > 0.9, f"image/mask misaligned (IoU {overlap:.2f})"
    return {"image_mask_iou": round(overlap, 3)}


def check_gradcam() -> dict:
    import timm
    from pytorch_grad_cam import GradCAM

    model = timm.create_model("resnet50", pretrained=False, num_classes=4).cuda().eval()
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    out = cam(input_tensor=torch.randn(1, 3, 256, 256, device="cuda"), targets=None)
    assert out.shape == (1, 256, 256), out.shape
    return {"output_shape": list(out.shape)}


def check_kaggle_file() -> dict:
    """Existence and permission bits ONLY - the file is never opened (CLAUDE.md §5)."""
    p = Path.home() / ".kaggle" / "kaggle.json"
    if not p.exists():
        raise FileNotFoundError("~/.kaggle/kaggle.json missing")
    mode = stat.S_IMODE(p.stat().st_mode)
    assert mode == 0o600, f"mode is {oct(mode)}, expected 0o600"
    return {"mode": oct(mode)}


def check_git_gh() -> dict:
    def out(cmd: list[str]) -> str:
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    name, email = out(["git", "config", "user.name"]), out(["git", "config", "user.email"])
    gh = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True).returncode == 0
    assert name and email, "git user.name/user.email not set"
    assert gh, "gh auth status failed"
    return {"git_user_name_set": True, "git_user_email_set": True, "gh_authenticated": True}


def system_info() -> dict:
    mem = {
        k: int(v.split()[0])
        for k, v in (ln.split(":", 1) for ln in open("/proc/meminfo"))
        if k in ("MemTotal", "MemAvailable")
    }
    prop = torch.cuda.get_device_properties(0)
    return {
        "os": platform.platform(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": prop.name,
        "compute_capability": f"{prop.major}.{prop.minor}",
        "vram_total_gib": round(prop.total_memory / 2**30, 2),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "cpu_count": os.cpu_count(),
        "ram_total_gib": round(mem["MemTotal"] / 2**20, 1),
        "ram_available_gib": round(mem["MemAvailable"] / 2**20, 1),
        "disk_free_gib": round(shutil.disk_usage(REPO_ROOT).free / 2**30, 1),
        "library_versions": {lib: (metadata.version(lib) if _has(lib) else None) for lib in LIBS},
    }


def _has(dist: str) -> bool:
    try:
        metadata.version(dist)
        return True
    except metadata.PackageNotFoundError:
        return False


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="P0-ENV-001")
    ap.add_argument(
        "--out",
        type=Path,
        default=METRICS / "env_check.json",
        help="record path; a later re-check (P7) writes elsewhere so the P0 evidence is not overwritten",
    )
    args = ap.parse_args(argv)
    set_seed(42)
    checks = {
        "a_cuda_matmul_4096": _run("a", check_matmul),
        "b_efficientnet_b0_fwd_bwd": _run("b", lambda: check_timm("efficientnet_b0")),
        "c_resnet50_fwd_bwd": _run("c", lambda: check_timm("resnet50")),
        "d_smp_unet_resnet34_fwd_bwd": _run("d", check_smp),
        "e_albumentations_image_mask": _run("e", check_albu),
        "f_gradcam_resnet50": _run("f", check_gradcam),
        "g_kaggle_json_mode_600": _run("g", check_kaggle_file),
        "h_git_identity_and_gh_auth": _run("h", check_git_gh),
    }
    metrics = {"system": system_info(), "checks": checks, "all_passed": all(c["pass"] for c in checks.values())}
    out = args.out.resolve()
    rec = build_run_record(
        args.run_id,
        int(args.run_id[1]),
        "ENV",
        {"amp_dtype": str(_amp_dtype())},
        42,
        metrics,
        [str(out.relative_to(REPO_ROOT))],
    )
    save_run_record(rec, out)
    for k, c in checks.items():
        print(("PASS" if c["pass"] else "FAIL"), k, "" if c["pass"] else c["message"])
    print("saved", out)


if __name__ == "__main__":
    main()
