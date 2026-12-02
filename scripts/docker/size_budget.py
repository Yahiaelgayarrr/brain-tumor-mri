"""Image size: measure it, derive the budget, and check against it (P8a.5, Brief K6, D-023).

Why this measure: ``docker image inspect --format '{{.Size}}'`` depends on the storage driver. With the
containerd image store (this laptop) it adds the compressed blobs to the unpacked layers; with the classic
overlay2 store (most CI runners) it is the unpacked layers only. The budget is therefore on the **sum of the
uncompressed layer sizes** (``docker history --human=false``). That sum is not identical on both either: the laptop
and the CI runner differ by about 5 % on the same layers. The enforced figure is the CI one, and the committed
budget is derived from it. ``.Size`` is recorded next to it for information.

Budget = measured + 10 %, rounded UP to the next 50 MB (decimal megabytes, 1 MB = 1,000,000 bytes), as D-023
asks (the percentage is in the D-023 range 5-20 %).

Commands (``IMAGE`` is a local image reference):

* ``measure IMAGE``  print the measurements as JSON
* ``record IMAGE``   write configs/docker_budget.yaml from a first measurement (refuses to overwrite)
* ``check IMAGE``    exit 1 if the image is larger than the budget in configs/docker_budget.yaml
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BUDGET_FILE = REPO_ROOT / "configs" / "docker_budget.yaml"
MB = 1_000_000
MARGIN_PERCENT = 10  # D-023 range 5-20
ROUND_UP_MB = 50


def budget_bytes(measured: int, margin_percent: float = MARGIN_PERCENT, round_up_mb: int = ROUND_UP_MB) -> int:
    """``measured`` plus the margin, rounded up to the next multiple of ``round_up_mb`` megabytes (never down)."""
    if measured <= 0:
        raise ValueError("the measured size must be positive")
    step = round_up_mb * MB
    exact = Fraction(measured) * (100 + Fraction(margin_percent)) / 100  # exact: no float rounding at a boundary
    return math.ceil(exact / step) * step


def size_problems(measured: int, budget: int) -> list[str]:
    """Empty when ``measured`` fits the budget, else one readable line."""
    if measured <= budget:
        return []
    return [f"image is {measured:,} bytes, budget {budget:,} bytes: {measured - budget:,} bytes over"]


def layer_sizes(history_lines: list[str]) -> list[int]:
    """Sizes in bytes from ``docker history --human=false --format '{{.Size}}'`` (0 for metadata-only layers)."""
    return [int(line.strip()) for line in history_lines if line.strip()]


def docker_json(args: list[str]) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout


def measure(image: str) -> dict:
    """The uncompressed layer sum (the budget measure), ``.Size`` of ``docker image inspect`` and the biggest layers."""
    history = docker_json(["history", "--no-trunc", "--human=false", "--format", "{{.Size}}\t{{.CreatedBy}}", image])
    rows = [line.split("\t", 1) for line in history.splitlines() if line.strip()]
    layers = [{"bytes": int(size), "created_by": created.strip()[:160]} for size, created in rows]
    inspect = json.loads(docker_json(["image", "inspect", image]))[0]
    return {
        "image": image,
        "layer_sum_bytes": sum(layer["bytes"] for layer in layers),
        "inspect_size_bytes": int(inspect["Size"]),
        "n_layers_with_content": sum(1 for layer in layers if layer["bytes"] > 0),
        "biggest_layers": sorted(layers, key=lambda layer: -layer["bytes"])[:8],
    }


def load_budget(path: Path = BUDGET_FILE) -> dict:
    return yaml.safe_load(path.read_text())


def record(image: str, path: Path = BUDGET_FILE) -> dict:
    """Write the budget file from one measurement. Refuses to overwrite: a changed budget is a reviewed decision."""
    if path.exists():
        raise FileExistsError(f"{path} exists; delete it deliberately (and say why in the log) to measure again")
    m = measure(image)
    measured = m["layer_sum_bytes"]
    doc = {
        "metric": "sum of uncompressed layer sizes: docker history --human=false",
        "measured_bytes": measured,
        "measured_inspect_size_bytes": m["inspect_size_bytes"],
        "measured_inspect_size_note": "docker image inspect .Size on the containerd image store also counts "
        "the compressed blobs; shown for information, not enforced",
        "measured_date": datetime.date.today().isoformat(),
        "margin_percent": MARGIN_PERCENT,
        "round_up_mb": ROUND_UP_MB,
        "derivation": f"measured {measured:,} bytes + {MARGIN_PERCENT} % = "
        f"{measured * (100 + MARGIN_PERCENT) / 100:,.0f}, rounded up to the next {ROUND_UP_MB} MB "
        "(1 MB = 1,000,000 bytes)",
        "budget_bytes": budget_bytes(measured),
    }
    path.write_text(
        "# Image size budget (D-023, Brief K6). Written by scripts/docker/size_budget.py record.\n"
        + yaml.safe_dump(doc, sort_keys=False, width=120)
    )
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "record", "check"))
    parser.add_argument("image")
    parser.add_argument("--budget-file", type=Path, default=BUDGET_FILE)
    args = parser.parse_args(argv)
    try:
        if args.command == "measure":
            print(json.dumps(measure(args.image), indent=2))
            return 0
        if args.command == "record":
            print(json.dumps(record(args.image, args.budget_file), indent=2))
            return 0
        budget = load_budget(args.budget_file)
        measured = measure(args.image)["layer_sum_bytes"]
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    problems = size_problems(measured, int(budget["budget_bytes"]))
    for line in problems:
        print(f"SIZE: {line}")
    limit = int(budget["budget_bytes"])
    print(f"image size {measured:,} bytes, budget {limit:,} bytes: {'OK' if not problems else 'OVER'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
