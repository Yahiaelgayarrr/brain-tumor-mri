"""Print the hashed blocks of a few packages from ``requirements/ci-cpu.txt`` (P8a.5, builder stage).

Why: the image installs its own package with ``--no-build-isolation`` (nothing is fetched at build time
that is not pinned), so the build backend, setuptools, has to be installed first, from the same pins and
hashes as everything else. This copies its block out of the one source of truth instead of typing a second
pin. Standard library only (the builder runs it with the system python).

Run: ``python scripts/docker/slice_requirements.py requirements/ci-cpu.txt setuptools > /tmp/build-backend.txt``
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci"))
import gen_ci_requirements as gen  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print("usage: slice_requirements.py REQUIREMENTS_FILE NAME [NAME ...]", file=sys.stderr)
        return 2
    try:
        sys.stdout.write(gen.slice_requirements(Path(args[0]).read_text(encoding="utf-8"), args[1:]))
    except (OSError, gen.RequirementsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
