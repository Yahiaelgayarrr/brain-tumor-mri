"""Derive ``requirements/ci-cpu.txt`` from ``requirements/venv-freeze.txt`` (D-022 item 2, CLAUDE.md §3 exception A26).

Why: CI runners and Docker build stages have no GPU, but must run the same package versions as the environment that produced
the reported numbers. So the CPU file is never written by hand: it is the committed ``.venv`` snapshot with the CUDA packages
removed and the CPU builds of the same torch / torchvision releases put in their place. The set of pins is a pure function of
the snapshot; only the hashes come from the package indexes.

Run: ``python scripts/ci/gen_ci_requirements.py`` (needs ``uv`` and network; resolves only, installs nothing).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FREEZE = REPO_ROOT / "requirements" / "venv-freeze.txt"
OUTPUT = REPO_ROOT / "requirements" / "ci-cpu.txt"

PYTHON_VERSION = "3.11"
PYTHON_PLATFORM = "x86_64-unknown-linux-gnu"
PYPI = "https://pypi.org/simple"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"

#: A26: the only CPU wheels allowed. The generator refuses a snapshot whose torch releases differ from these.
CPU_PINS = {"torch": "2.15.0+cpu", "torchvision": "0.29.2+cpu"}
#: Packages that exist only to run torch on CUDA: exact names, then name prefixes.
CUDA_NAMES = frozenset({"triton"})
CUDA_PREFIXES = ("nvidia-", "cuda-")

PIN_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)$")
LOCAL_LINE = re.compile(r"^(-e\s|--editable\s|file:|[./])|\s@\s*file:")
HASH_LINE = re.compile(r"^--hash=sha256:[0-9a-f]{64}( \\)?$")
INDEX_NOTE = re.compile(r"^# from (\S+)$")


class RequirementsError(ValueError):
    """The snapshot or the resolved file is not what the rules allow."""


@dataclass(frozen=True)
class Pin:
    """One requirement of the resolved file: why the hash count and index are kept: both are checked, not assumed."""

    version: str
    n_hashes: int
    index: str | None


def normalize(name: str) -> str:
    """PEP 503 name, so ``pydantic_core`` and ``pydantic-core`` compare equal."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_freeze(text: str) -> tuple[dict[str, str], list[str]]:
    """``(pins, local entries)`` of a ``uv pip freeze`` output; any other line is an error, so nothing is silently lost."""
    pins: dict[str, str] = {}
    local: list[str] = []
    for line in (raw.strip() for raw in text.splitlines()):
        if not line or line.startswith("#"):
            continue
        if LOCAL_LINE.search(line):
            local.append(line)
            continue
        match = PIN_LINE.match(line)
        if not match:
            raise RequirementsError(f"snapshot line is not an exact 'name==version' pin: {line!r}")
        name = normalize(match[1])
        if name in pins:
            raise RequirementsError(f"snapshot lists {name} twice")
        pins[name] = match[2]
    return pins, local


def is_cuda_only(name: str) -> bool:
    """True for packages a CPU torch does not need (the resolver proves this: a needed one would come back and be refused)."""
    return name in CUDA_NAMES or name.startswith(CUDA_PREFIXES)


def split_pins(pins: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """``(pins of the CPU environment, names dropped from the snapshot)``; torch / torchvision are replaced, not just dropped."""
    for name, cpu_version in CPU_PINS.items():
        base = cpu_version.split("+")[0]
        if pins.get(name, "").split("+")[0] != base:
            raise RequirementsError(
                f"snapshot has {name}=={pins.get(name)}, but the allowed CPU wheel is {cpu_version} (A26)"
            )
    if "torchaudio" in pins:
        raise RequirementsError(
            "the snapshot has torchaudio; the project did not use it when the CPU pins were chosen (A26)"
        )
    dropped = sorted(n for n in pins if n in CPU_PINS or is_cuda_only(n))
    kept = {n: v for n, v in pins.items() if n not in dropped}
    return {**kept, **CPU_PINS}, dropped


def expected_pins(freeze_text: str) -> dict[str, str]:
    """The ``name -> version`` set that ``ci-cpu.txt`` must contain for this snapshot."""
    pins, _ = parse_freeze(freeze_text)
    return split_pins(pins)[0]


def parse_requirements(text: str) -> dict[str, Pin]:
    """Read a hashed requirements file. Only exact pins, their hashes and comments are accepted (no options, no ranges)."""
    entries: dict[str, list] = {}
    current: str | None = None
    for line in (raw.strip() for raw in text.splitlines()):
        if not line:
            continue
        if line.startswith("#"):
            note = INDEX_NOTE.match(line)
            if note and current:
                entries[current][2] = note[1]
        elif HASH_LINE.match(line) and current:
            entries[current][1] += 1
        else:
            match = PIN_LINE.match(line.removesuffix("\\").strip())
            if not match:
                raise RequirementsError(f"line is not an exact 'name==version' pin or a hash: {line!r}")
            current = normalize(match[1])
            if current in entries:
                raise RequirementsError(f"{current} is pinned twice")
            entries[current] = [match[2], 0, None]
    return {name: Pin(*values) for name, values in entries.items()}


def diff_pins(expected: dict[str, str], actual: dict[str, str], expected_name: str, actual_name: str) -> list[str]:
    """Readable differences between two ``name -> version`` sets (empty = identical)."""
    lines = [
        f"missing from {actual_name}: {n}=={expected[n]} (in {expected_name})"
        for n in sorted(expected.keys() - actual.keys())
    ]
    lines += [
        f"extra in {actual_name}: {n}=={actual[n]} (not in {expected_name})"
        for n in sorted(actual.keys() - expected.keys())
    ]
    lines += [
        f"version differs: {n} is {expected[n]} in {expected_name} but {actual[n]} in {actual_name}"
        for n in sorted(expected.keys() & actual.keys())
        if expected[n] != actual[n]
    ]
    return lines


def file_problems(pins: dict[str, Pin]) -> list[str]:
    """Rules on the resolved file that a version comparison cannot see: hashes present, each package from the right index."""
    problems = [f"{n}: no sha256 hash" for n, p in sorted(pins.items()) if p.n_hashes == 0]
    for name, pin in sorted(pins.items()):
        wanted = TORCH_INDEX if name in CPU_PINS else PYPI
        if pin.index != wanted:
            problems.append(f"{name}: resolved from {pin.index}, expected {wanted}")
    return problems


def header(dropped: list[str], local: list[str]) -> str:
    """The explanation written at the top of the generated file."""
    added = ", ".join(f"{n}=={v}" for n, v in CPU_PINS.items())
    return "\n".join(
        [
            "# GENERATED by scripts/ci/gen_ci_requirements.py from requirements/venv-freeze.txt. Do not edit by hand.",
            "# CPU environment for CI runners and Docker build stages only (CLAUDE.md §3, exception A26). Never install it into .venv.",
            f"# Python {PYTHON_VERSION}, {PYTHON_PLATFORM}.",
            "#",
            "# Install:",
            "#   uv pip install --require-hashes --torch-backend cpu -r requirements/ci-cpu.txt",
            "#",
            "# Index strategy: 'uv --torch-backend cpu' sends only the PyTorch-ecosystem packages to",
            f"# {TORCH_INDEX}; every other package comes from {PYPI}.",
            "# The PyTorch index also mirrors some ordinary packages (numpy, pillow, ...), so adding it as an extra index would let",
            "# them come from there, and 'unsafe-best-match' would mix indexes freely. Each pin below records its index ('# from').",
            "#",
            f"# Dropped from the snapshot (torch family and CUDA-only): {', '.join(dropped)}",
            f"# Added: {added} (CPU wheels of the same releases).",
            "# torchaudio: not added; it is not in the snapshot and no module in src/, app/, scripts/ or tests/ imports it.",
            f"# Excluded local entries ({len(local)}): the project is installed separately from the checkout.",
            "",
        ]
    )


def resolve(pins: dict[str, str]) -> str:
    """``uv pip compile`` of exactly these pins, with hashes. Resolution only: nothing is installed."""
    with tempfile.TemporaryDirectory(prefix="btmri-ci-req-") as tmp:
        (Path(tmp) / "ci-cpu.in").write_text("".join(f"{n}=={v}\n" for n, v in sorted(pins.items())), encoding="utf-8")
        command = [
            "uv",
            "pip",
            "compile",
            "ci-cpu.in",
            "--python-version",
            PYTHON_VERSION,
            "--python-platform",
            PYTHON_PLATFORM,
            "--torch-backend",
            "cpu",
            "--default-index",
            PYPI,
            "--generate-hashes",
            "--emit-index-annotation",
            "--no-header",
            "--no-config",
            "--quiet",
            "--output-file",
            "ci-cpu.txt",
        ]
        try:
            subprocess.run(command, cwd=tmp, check=True)
        except FileNotFoundError as exc:
            raise RequirementsError("uv is not installed") from exc
        except subprocess.CalledProcessError as exc:
            raise RequirementsError(f"uv pip compile failed (exit {exc.returncode}); see its message above") from exc
        return (Path(tmp) / "ci-cpu.txt").read_text(encoding="utf-8")


def generate(freeze_text: str, resolver=resolve) -> str:
    """The full text of ``ci-cpu.txt``. Refuses a resolution that added, removed or changed any package."""
    pins, local = parse_freeze(freeze_text)
    cpu, dropped = split_pins(pins)
    body = resolver(cpu)
    resolved = parse_requirements(body)
    problems = diff_pins(cpu, {n: p.version for n, p in resolved.items()}, "the snapshot rules", "the resolution")
    problems += file_problems(resolved)
    if problems:
        raise RequirementsError("resolution rejected:\n  " + "\n  ".join(problems))
    return header(dropped, local) + body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    try:
        text = generate(args.freeze.read_text(encoding="utf-8"))
    except RequirementsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({len(parse_requirements(text))} pins)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
