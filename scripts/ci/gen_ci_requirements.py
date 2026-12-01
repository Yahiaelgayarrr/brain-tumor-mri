"""Derive ``requirements/ci-cpu.txt`` from ``requirements/venv-freeze.txt`` (D-022 item 2, CLAUDE.md §3 exception A26).

Why: CI runners and Docker build stages have no GPU, but must run the same package versions as the environment that produced
the reported numbers. So the CPU file is never written by hand: it is the committed ``.venv`` snapshot with the CUDA packages
removed and the CPU builds of the same torch / torchvision releases put in their place. The set of pins is a pure function of
the snapshot; only the hashes come from the package indexes.

P8a.5 adds the runtime file: ``requirements/runtime-cpu.txt`` is the part of ``ci-cpu.txt`` that the container needs at run time,
chosen by a root list (``configs/ci/runtime_roots.yaml``, a written reason per root) and its dependency closure. Same pins, same
hashes, same indexes as ``ci-cpu.txt``: it can only be smaller, never different.

Run: ``python scripts/ci/gen_ci_requirements.py`` (needs ``uv`` and network; resolves only, installs nothing).
``--runtime-only`` rewrites just the runtime files from the committed ``ci-cpu.txt``.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
FREEZE = REPO_ROOT / "requirements" / "venv-freeze.txt"
OUTPUT = REPO_ROOT / "requirements" / "ci-cpu.txt"
RUNTIME_SPEC = REPO_ROOT / "configs" / "ci" / "runtime_roots.yaml"
RUNTIME_OUTPUT = REPO_ROOT / "requirements" / "runtime-cpu.txt"
OVERRIDES_OUTPUT = REPO_ROOT / "requirements" / "runtime-overrides.txt"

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


# ------------------------------------------------------------------ runtime file (P8a.5)
@dataclass(frozen=True)
class RuntimeSpec:
    """``configs/ci/runtime_roots.yaml``: the roots, the cut dependency edges and the names that must never ship."""

    roots: tuple[str, ...]
    overrides: tuple[str, ...]
    forbidden: tuple[str, ...]  # fnmatch patterns on normalised names


@dataclass(frozen=True)
class Block:
    """One package of a hashed file with the hash values (``Pin`` only counts them): needed to prove 'same hashes'."""

    version: str
    hashes: frozenset[str]
    index: str | None


def parse_runtime_spec(text: str) -> RuntimeSpec:
    """Read the YAML spec. Every root, override and forbidden pattern must carry a non-empty reason (the point of the file)."""
    import yaml  # local: the Docker builder stage runs the slicer with the bare system python

    data = yaml.safe_load(text) or {}
    out: dict[str, tuple[str, ...]] = {}
    for section, key in (("roots", "name"), ("overrides", "name"), ("forbidden", "pattern")):
        items = data.get(section) or []
        if section == "roots" and not items:
            raise RequirementsError("runtime spec: 'roots' is empty")
        names = []
        for item in items:
            if not isinstance(item, dict) or not item.get(key) or not str(item.get("reason", "")).strip():
                raise RequirementsError(
                    f"runtime spec: every entry of '{section}' needs '{key}' and a reason: {item!r}"
                )
            names.append(normalize(str(item[key])) if key == "name" else str(item[key]).lower())
        out[section] = tuple(names)
    return RuntimeSpec(out["roots"], out["overrides"], out["forbidden"])


def parse_blocks(text: str) -> dict[str, Block]:
    """``name -> Block`` of a hashed requirements file (pin, every hash value, the ``# from`` index)."""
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
            entries[current][1].add(line.removeprefix("--hash=sha256:").removesuffix(" \\"))
        else:
            match = PIN_LINE.match(line.removesuffix("\\").strip())
            if not match:
                raise RequirementsError(f"line is not an exact 'name==version' pin or a hash: {line!r}")
            current = normalize(match[1])
            if current in entries:
                raise RequirementsError(f"{current} is pinned twice")
            entries[current] = [match[2], set(), None]
    return {name: Block(v, frozenset(h), i) for name, (v, h, i) in entries.items()}


def render_blocks(blocks: dict[str, Block], names: list[str] | None = None) -> str:
    """The canonical text of some blocks: pin, one hash per line (sorted), the index note. No ``# via`` lines (they name
    packages of the bigger file)."""
    lines: list[str] = []
    for name in sorted(names if names is not None else blocks):
        block = blocks[name]
        lines.append(f"{name}=={block.version} \\")
        lines += [f"    --hash=sha256:{h} \\" for h in sorted(block.hashes)[:-1]]
        lines.append(f"    --hash=sha256:{sorted(block.hashes)[-1]}")
        if block.index:
            lines.append(f"    # from {block.index}")
    return "\n".join(lines) + "\n"


def is_forbidden(name: str, spec: RuntimeSpec) -> str | None:
    """The first forbidden pattern that matches ``name``, else None."""
    return next((p for p in spec.forbidden if fnmatch.fnmatchcase(name, p)), None)


def overrides_text(spec: RuntimeSpec) -> str:
    """``requirements/runtime-overrides.txt``: a requirement that is never true on any platform removes the dependency edge."""
    lines = [
        "# GENERATED by scripts/ci/gen_ci_requirements.py from configs/ci/runtime_roots.yaml. Do not edit by hand.",
        "# `uv pip install --override`: each line replaces every dependency on that package by one that can never apply,",
        "# which cuts the edge (reason per entry in the YAML). Without it --require-hashes would pull the build tool in.",
    ]
    lines += [f'{name} ; python_version < "0"' for name in spec.overrides]
    return "\n".join(lines) + "\n"


def resolve_closure(spec: RuntimeSpec, ci_text: str) -> set[str]:
    """Names of the dependency closure of the roots, resolved by ``uv pip compile`` with ``ci-cpu.txt`` as constraints (so the
    resolver cannot pick another version) and the override file (cut edges). Resolution only: nothing is installed."""
    with tempfile.TemporaryDirectory(prefix="btmri-runtime-req-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "roots.in").write_text("".join(f"{n}\n" for n in spec.roots), encoding="utf-8")
        blocks = parse_blocks(ci_text)
        (tmp_path / "constraints.txt").write_text(
            "".join(f"{n}=={b.version}\n" for n, b in sorted(blocks.items())), encoding="utf-8"
        )
        (tmp_path / "overrides.txt").write_text(overrides_text(spec), encoding="utf-8")
        command = [
            "uv", "pip", "compile", "roots.in", "-c", "constraints.txt", "--override", "overrides.txt",
            "--python-version", PYTHON_VERSION, "--python-platform", PYTHON_PLATFORM, "--torch-backend", "cpu",
            "--default-index", PYPI, "--no-header", "--no-annotate", "--no-config", "--quiet",
            "--output-file", "closure.txt",
        ]  # fmt: skip
        try:
            subprocess.run(command, cwd=tmp, check=True)
        except FileNotFoundError as exc:
            raise RequirementsError("uv is not installed") from exc
        except subprocess.CalledProcessError as exc:
            raise RequirementsError(f"uv pip compile of the runtime roots failed (exit {exc.returncode})") from exc
        resolved = (tmp_path / "closure.txt").read_text(encoding="utf-8")
    return {
        normalize(PIN_LINE.match(line.strip())[1]) for line in resolved.splitlines() if PIN_LINE.match(line.strip())
    }


def runtime_header(spec: RuntimeSpec, shipped: int, dropped: list[str]) -> str:
    return "\n".join(
        [
            "# GENERATED by scripts/ci/gen_ci_requirements.py from requirements/ci-cpu.txt and configs/ci/runtime_roots.yaml. Do not edit by hand.",
            "# What the container needs at run time (D-023, Brief K1): the dependency closure of the roots below. Same pins, hashes and",
            "# indexes as ci-cpu.txt; development, test, audit and build tools are not in it (forbidden list in the YAML).",
            "#",
            "# Install (builder stage; no --no-deps, so a package missing from this closure fails the build):",
            "#   uv pip install --require-hashes --no-build --torch-backend cpu --override requirements/runtime-overrides.txt -r requirements/runtime-cpu.txt",
            "#",
            f"# Roots ({len(spec.roots)}): {', '.join(spec.roots)}",
            f"# Packages: {shipped}. In ci-cpu.txt but not shipped ({len(dropped)}): {', '.join(dropped)}",
            "",
        ]
    )


def generate_runtime(
    ci_text: str, spec: RuntimeSpec, closure: Callable[[RuntimeSpec, str], set[str]] = resolve_closure
) -> str:
    """The full text of ``runtime-cpu.txt``. Refuses a closure with a name that is not in ``ci-cpu.txt`` (it would be a version
    nobody tested), a missing root, or a forbidden package."""
    blocks = parse_blocks(ci_text)
    names = closure(spec, ci_text)
    problems = [f"{n}: in the runtime closure but not in ci-cpu.txt" for n in sorted(names - blocks.keys())]
    problems += [f"root {n}: not in ci-cpu.txt" for n in spec.roots if n not in blocks]
    problems += [f"root {n}: missing from the closure" for n in spec.roots if n not in names]
    for n in sorted(names):
        pattern = is_forbidden(n, spec)
        if pattern:
            problems.append(
                f"{n}: matches the forbidden pattern {pattern!r} (cut the edge with 'overrides' if it is safe)"
            )
    if problems:
        raise RequirementsError("runtime closure rejected:\n  " + "\n  ".join(problems))
    dropped = sorted(blocks.keys() - names)
    return runtime_header(spec, len(names), dropped) + render_blocks(blocks, sorted(names))


def runtime_problems(ci_text: str, runtime_text: str, spec: RuntimeSpec, overrides_file: str) -> list[str]:
    """Drift check of the committed runtime files, from text alone (no network, no environment): the runtime file is a
    subset of ``ci-cpu.txt`` with identical pins, hashes and index; holds every root; holds nothing forbidden; and the override
    file is what the spec says."""
    ci, runtime = parse_blocks(ci_text), parse_blocks(runtime_text)
    problems = []
    for name, block in sorted(runtime.items()):
        if name not in ci:
            problems.append(f"{name}: in runtime-cpu.txt but not in ci-cpu.txt")
        elif block != ci[name]:
            problems.append(
                f"{name}: pin, hashes or index differ from ci-cpu.txt ({block.version} vs {ci[name].version})"
            )
        pattern = is_forbidden(name, spec)
        if pattern:
            problems.append(f"{name}: forbidden in the runtime file (pattern {pattern!r})")
    problems += [f"root {n} is missing from runtime-cpu.txt" for n in spec.roots if n not in runtime]
    problems += [f"{n}: no sha256 hash" for n, b in sorted(runtime.items()) if not b.hashes]
    if overrides_file != overrides_text(spec):
        problems.append("runtime-overrides.txt is not what configs/ci/runtime_roots.yaml says (run the generator)")
    return problems


def slice_requirements(ci_text: str, names: list[str]) -> str:
    """The blocks of some packages of a hashed file, for ``uv pip install --require-hashes`` (the build backend is installed
    from the same hashes as everything else, in the builder only)."""
    blocks = parse_blocks(ci_text)
    wanted = [normalize(n) for n in names]
    missing = [n for n in wanted if n not in blocks]
    if missing:
        raise RequirementsError(f"not in the requirements file: {', '.join(missing)}")
    return render_blocks(blocks, wanted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--spec", type=Path, default=RUNTIME_SPEC)
    parser.add_argument("--runtime-output", type=Path, default=RUNTIME_OUTPUT)
    parser.add_argument("--overrides-output", type=Path, default=OVERRIDES_OUTPUT)
    parser.add_argument(
        "--runtime-only", action="store_true", help="keep the committed ci-cpu.txt; rewrite only the runtime files"
    )
    args = parser.parse_args(argv)
    try:
        if args.runtime_only:
            text = args.output.read_text(encoding="utf-8")
        else:
            text = generate(args.freeze.read_text(encoding="utf-8"))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"wrote {args.output} ({len(parse_requirements(text))} pins)")
        spec = parse_runtime_spec(args.spec.read_text(encoding="utf-8"))
        runtime = generate_runtime(text, spec)
    except RequirementsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.runtime_output.write_text(runtime, encoding="utf-8")
    args.overrides_output.write_text(overrides_text(spec), encoding="utf-8")
    print(f"wrote {args.runtime_output} ({len(parse_blocks(runtime))} pins) and {args.overrides_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
