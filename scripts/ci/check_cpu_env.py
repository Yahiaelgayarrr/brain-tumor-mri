"""Check an installed CPU environment against ``requirements/ci-cpu.txt`` (Brief C2). For CI runners and Docker stages only.

Why: the drift check compares files; this checks what was really installed: a CPU build of the same torch release (no CUDA
runtime linked), the matching torchvision, and every other package at its pinned version. Do not run it against ``.venv``,
which is the CUDA environment and fails it by design (A26).

Run (inside the CPU environment): ``python scripts/ci/check_cpu_env.py``.
"""

from __future__ import annotations

import argparse
import sys
from importlib import metadata
from pathlib import Path

import gen_ci_requirements as gen

TORCH_BASE = "2.15.0"
TORCHVISION_BASE = "0.29.2"
#: Installed alongside the pins by design: the project itself and the installer tools a fresh environment starts with.
ALLOWED_EXTRA = frozenset({"btmri", "pip", "uv", "wheel"})


def problems(
    pins: dict[str, str],
    installed: dict[str, str],
    torch_version: str,
    torch_cuda: str | None,
    torchvision_version: str,
) -> list[str]:
    """Every way the environment differs from the requirement (empty = pass). Pure, so it is testable without CPU torch."""
    found = []
    if torch_version.split("+")[0] != TORCH_BASE:
        found.append(f"torch.__version__ is {torch_version}, expected base {TORCH_BASE}")
    if torch_cuda is not None:
        found.append(f"torch.version.cuda is {torch_cuda}, expected None (CPU build)")
    if torchvision_version.split("+")[0] != TORCHVISION_BASE:
        found.append(f"torchvision.__version__ is {torchvision_version}, expected base {TORCHVISION_BASE}")
    wanted_extra = {n: v for n, v in installed.items() if n not in ALLOWED_EXTRA}
    return found + gen.diff_pins(pins, wanted_extra, "ci-cpu.txt", "the installed environment")


def installed_packages() -> dict[str, str]:
    """``name -> version`` of every distribution this interpreter can import."""
    return {gen.normalize(d.metadata["Name"]): d.version for d in metadata.distributions()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ci", type=Path, default=gen.OUTPUT)
    args = parser.parse_args(argv)
    import torch  # imported here so that the pure check above does not need it
    import torchvision

    pins = {n: p.version for n, p in gen.parse_requirements(args.ci.read_text(encoding="utf-8")).items()}
    found = problems(pins, installed_packages(), torch.__version__, torch.version.cuda, torchvision.__version__)
    print(
        f"torch {torch.__version__} (cuda {torch.version.cuda}), torchvision {torchvision.__version__}, {len(pins)} pins"
    )
    for line in found:
        print(f"  - {line}")
    print("CPU environment check: " + ("FAIL" if found else "PASS"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
