"""Policy (b): repository hygiene (D-022 item 3b; CLAUDE.md §9; D-021).

Why: data, model weights and credentials must never enter git. ``--head`` checks what is tracked now (every push).
``--history`` checks everything reachable from any ref, because deleting a file does not remove it from a repository
that is about to become public (Brief gate V1b).

Run: ``python scripts/ci/policy/policy_hygiene.py --head`` (``make policy``) or ``--history`` (``make history-scan``).
"""

from __future__ import annotations

import argparse
import sys
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

import policy_common as common

NAME = "policy-hygiene"
MAX_BYTES = 10_000_000  # "10 MB" read as 10^7 bytes, the stricter of the two readings
FORBIDDEN_DIRS = ("data", "models", "logs")  # at the repository root only: src/btmri/data is code
WEIGHT_SUFFIXES = (".pt", ".pth", ".safetensors", ".ckpt", ".onnx")
SECRET_NAMES = ("kaggle.json", ".env", "*.pem", "id_rsa*")
GITLINK = "160000"


def violations_of(path: str, size: int) -> list[str]:
    """Why a file at this path and size must not be in git (empty = allowed)."""
    parts = PurePosixPath(path).parts
    name = parts[-1].lower()
    reasons = []
    if len(parts) > 1 and parts[0] in FORBIDDEN_DIRS:
        reasons.append(f"under {parts[0]}/")
    if name.endswith(WEIGHT_SUFFIXES):
        reasons.append("model weight file")
    if any(fnmatch(name, pattern) for pattern in SECRET_NAMES):
        reasons.append("credential file name")
    if size > MAX_BYTES:
        reasons.append(f"{size} bytes, limit {MAX_BYTES}")
    return reasons


def object_sizes(root: Path, shas: list[str]) -> dict[str, tuple[str, int]]:
    """``sha -> (type, size)`` from one ``git cat-file --batch-check`` call."""
    if not shas:
        return {}
    out = common.git_bytes(root, "cat-file", "--batch-check", stdin="".join(f"{s}\n" for s in shas).encode())
    sizes = {}
    for line in out.decode().splitlines():
        fields = line.split()
        if len(fields) != 3:
            raise common.CheckError(f"git cat-file could not describe an object: {line}")
        sizes[fields[0]] = (fields[1], int(fields[2]))
    return sizes


def check_head(root: Path) -> tuple[list[str], dict]:
    """The index: exactly what the next commit would contain."""
    entries = []
    for record in common.git_bytes(root, "ls-files", "-s", "-z").decode("utf-8").split("\0"):
        if record:
            meta, path = record.split("\t", 1)
            mode, sha, _ = meta.split()
            if mode != GITLINK:
                entries.append((path, sha))
    sizes = object_sizes(root, sorted({sha for _, sha in entries}))
    problems = [f"{path}: {r}" for path, sha in sorted(entries) for r in violations_of(path, sizes[sha][1])]
    largest = max((sizes[sha][1] for _, sha in entries), default=0)
    return problems, {"mode": "head", "tracked_files": len(entries), "largest_file_bytes": largest}


def history_paths(root: Path) -> tuple[dict[tuple[str, str], str], int]:
    """``((path, blob) -> first commit that put it there, number of commits)`` over every ref, merges included."""
    out = common.git_bytes(
        root,
        "log",
        "--all",
        "--diff-merges=separate",
        "--no-renames",
        "--raw",
        "--no-abbrev",
        "-z",
        "--format=%x01%H",
    ).decode("utf-8")
    seen: dict[tuple[str, str], str] = {}
    commits: set[str] = set()
    commit, blob = "", None
    for token in out.split("\0"):
        token = token.lstrip("\n")
        if blob is not None:  # the token after a ":modes shas status" record is its path
            if blob:
                seen[token, blob] = commit  # newest first, so the last write is the oldest commit
            blob = None
        elif token.startswith("\x01"):
            commit = token[1:].strip()
            commits.add(commit)
        elif token.startswith(":"):
            fields = token.split()
            new_mode, new_sha = fields[1], fields[3]
            blob = "" if new_mode == GITLINK or set(new_sha) == {"0"} else new_sha
    return seen, len(commits)


def check_history(root: Path) -> tuple[list[str], dict]:
    """Every object reachable from any ref, with the commit and path that introduced each hit."""
    listed = common.git_bytes(root, "rev-list", "--objects", "--all").decode("utf-8").splitlines()
    named = {}
    for line in listed:
        sha, _, path = line.partition(" ")
        named[sha] = path
    sizes = object_sizes(root, list(named))
    blobs = {sha for sha, (kind, _) in sizes.items() if kind == "blob"}
    seen, n_commits = history_paths(root)
    # rev-list names a blob once, so a second path of the same content would be missed: the log supplies every path
    pairs = {(path, sha): commit for (path, sha), commit in seen.items() if sha in blobs}
    logged = {sha for _, sha in pairs}
    for sha in blobs - logged:
        pairs[named[sha], sha] = "(no commit diff)"
    problems = [
        f"commit {commit[:7]}: {path}: {reason}"
        for (path, sha), commit in sorted(pairs.items())
        for reason in violations_of(path, sizes[sha][1])
    ]
    summary = {
        "mode": "history",
        "commits": n_commits,
        "objects": len(named),
        "blobs": len(blobs),
        "path_blob_pairs": len(pairs),
        "largest_blob_bytes": max((sizes[s][1] for s in blobs), default=0),
    }
    return problems, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--head", action="store_true", help="tracked files")
    mode.add_argument("--history", action="store_true", help="every object reachable from any ref")
    parser.add_argument("--root", type=Path, default=common.REPO_ROOT)
    parser.add_argument("--json", type=Path, help="write a summary here")
    args = parser.parse_args(argv)
    try:
        violations, summary = (check_head if args.head else check_history)(args.root)
    except (common.CheckError, OSError) as exc:
        return common.cannot_run(NAME, exc)
    print(f"{NAME}: " + ", ".join(f"{k}={v}" for k, v in summary.items()))
    return common.finish(NAME, violations, summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
