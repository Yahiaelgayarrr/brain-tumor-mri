"""``code_hash``: a fingerprint of the code that produced a result.  ``python -m btmri.utils.code_hash``

Definition: sha256 over the sorted lines ``<path> <sha256(content)>`` for every git-tracked file under
``src/``, ``configs/``, ``tests/`` plus the ``Makefile``, content read from the WORKING TREE at call time.

Why: ``git_hash`` alone cannot tell whether the tree was dirty in a way that matters. Reading the working tree
means: *code_hash stored in a JSON == code_hash recomputed at the task's commit  =>  that commit's code produced it.*
(Files must be tracked, i.e. at least staged, to count; docs, data and reports are deliberately excluded.)
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from btmri.utils.paths import REPO_ROOT

TRACKED_ROOTS = ("src", "configs", "tests")
EXTRA_FILES = ("Makefile",)


def tracked_code_files(root: Path = REPO_ROOT) -> list[str]:
    """Sorted repo-relative paths of git-tracked files under src/, configs/, tests/ plus the Makefile.

    ``__pycache__`` and ``.pyc`` are ignored in case something odd got tracked.
    """
    out = subprocess.run(["git", "ls-files", "-z", *TRACKED_ROOTS, *EXTRA_FILES], cwd=root,
                         capture_output=True, text=True, check=True).stdout
    files = [f for f in out.split("\0") if f and "__pycache__" not in f and not f.endswith(".pyc")]
    return sorted(files)


def compute_code_hash(root: Path = REPO_ROOT) -> str:
    """sha256 over sorted (path, sha256(content)) lines; a tracked-but-deleted file is hashed as 'MISSING'."""
    lines = []
    for rel in tracked_code_files(root):
        p = root / rel
        digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "MISSING"
        lines.append(f"{rel} {digest}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    print(compute_code_hash())


if __name__ == "__main__":
    main()
