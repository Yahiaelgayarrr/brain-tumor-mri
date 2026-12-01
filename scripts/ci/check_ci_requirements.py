"""Drift check (D-022 item 2): ``requirements/ci-cpu.txt`` still matches the snapshot, and the snapshot still matches ``.venv``.

Why two comparisons: (a) catches a hand edit or a forgotten regeneration, and runs everywhere; (b) catches a package changed in
``.venv`` without ``make freeze``, and can only run where ``.venv`` exists. Only ``name==version`` pins are compared, not hash
lists, so a wheel uploaded upstream later cannot make CI fail on its own.

Also (P8a.5): ``runtime-cpu.txt`` is a subset of ``ci-cpu.txt`` with identical pins and hashes, holds every root of
``configs/ci/runtime_roots.yaml`` and nothing forbidden.

Run: ``make ci-env``. Exit status 0 = no drift, 1 = drift or an unreadable file.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import gen_ci_requirements as gen

VENV_PYTHON = gen.REPO_ROOT / ".venv" / "bin" / "python"


def check_generated(freeze_text: str, ci_text: str) -> list[str]:
    """(a) The committed CPU file against what the snapshot requires."""
    pins = gen.parse_requirements(ci_text)
    problems = gen.diff_pins(
        gen.expected_pins(freeze_text),
        {n: p.version for n, p in pins.items()},
        "venv-freeze.txt (CPU rules)",
        "ci-cpu.txt",
    )
    return problems + gen.file_problems(pins)


def check_live(freeze_text: str, live_text: str) -> list[str]:
    """(b) The committed snapshot against the environment as it is now. Local entries are compared by count, not by path."""
    pins, local = gen.parse_freeze(freeze_text)
    live_pins, live_local = gen.parse_freeze(live_text)
    problems = gen.diff_pins(pins, live_pins, "venv-freeze.txt", "the live .venv")
    if len(local) != len(live_local):
        problems.append(
            f"local (editable/file) entries: {len(local)} in venv-freeze.txt, {len(live_local)} in the live .venv"
        )
    return problems


def check_runtime(ci_text: str, runtime_text: str, spec_text: str, overrides_file: str) -> list[str]:
    """(c) The committed runtime files against ``ci-cpu.txt`` and the root list (P8a.5): a subset with identical pins and hashes,
    all roots present, nothing forbidden, the override file as generated."""
    return gen.runtime_problems(ci_text, runtime_text, gen.parse_runtime_spec(spec_text), overrides_file)


def live_freeze(python: Path) -> str:
    """``uv pip freeze`` of one interpreter."""
    try:
        done = subprocess.run(
            ["uv", "pip", "freeze", "--python", str(python)], check=True, capture_output=True, text=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise gen.RequirementsError(f"cannot read the live environment with uv: {exc}") from exc
    return done.stdout


def _report(title: str, problems: list[str]) -> None:
    print(f"{title}: {'OK' if not problems else f'{len(problems)} difference(s)'}")
    for line in problems:
        print(f"  - {line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freeze", type=Path, default=gen.FREEZE)
    parser.add_argument("--ci", type=Path, default=gen.OUTPUT)
    parser.add_argument("--runtime", type=Path, default=gen.RUNTIME_OUTPUT)
    parser.add_argument("--overrides", type=Path, default=gen.OVERRIDES_OUTPUT)
    parser.add_argument("--spec", type=Path, default=gen.RUNTIME_SPEC)
    parser.add_argument("--venv-python", type=Path, default=VENV_PYTHON, help="interpreter of the live environment")
    args = parser.parse_args(argv)
    try:
        freeze_text = args.freeze.read_text(encoding="utf-8")
        ci_text = args.ci.read_text(encoding="utf-8")
        generated = check_generated(freeze_text, ci_text)
        _report("ci-cpu.txt vs venv-freeze.txt", generated)
        runtime = check_runtime(
            ci_text,
            args.runtime.read_text(encoding="utf-8"),
            args.spec.read_text(encoding="utf-8"),
            args.overrides.read_text(encoding="utf-8"),
        )
        _report("runtime-cpu.txt vs ci-cpu.txt and the root list", runtime)
        if args.venv_python.exists():
            live = check_live(freeze_text, live_freeze(args.venv_python))
            _report("venv-freeze.txt vs live .venv", live)
        else:
            live = []
            print("live-venv comparison: not applicable (CI)")
    except (OSError, gen.RequirementsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if generated or runtime or live:
        print(
            "DRIFT: run `make freeze` (if .venv changed on purpose), then `python scripts/ci/gen_ci_requirements.py`.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
