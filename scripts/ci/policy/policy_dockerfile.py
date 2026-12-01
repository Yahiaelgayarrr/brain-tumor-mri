"""Policy (f): the Dockerfile and its build context follow the container rules (P8a.5, D-023, Brief K1/K2).

Why: the image's guarantees (pinned bases, no root, no secrets, nothing fetched from an unpinned URL, a small build
context) sit in a few lines of text that a later edit can undo without anybody noticing. This reads them and fails on:

1. a ``FROM`` without a ``@sha256:`` digest, or with the tag ``latest`` (a stage that starts from an earlier stage
   is fine);
2. a final stage without a ``USER`` or with ``USER root`` / ``0``;
3. a final stage without a ``HEALTHCHECK`` (or with ``HEALTHCHECK NONE``);
4. an ``ARG`` or ``ENV`` whose name contains TOKEN, SECRET, PASSWORD or KEY (secrets do not belong in build arguments or
   in the image environment);
5. ``ADD`` of an ``http://`` or ``https://`` URL (an unpinned download; use ``COPY`` of a verified file);
6. a ``.dockerignore`` whose first rule is not an ignore-all (``*``): the build context is an allowlist.

Pure Python: no Docker needed, so it runs in the unit tier and in ``make policy``. Local extension of C4 (P8a.5).
Run: ``python scripts/ci/policy/policy_dockerfile.py [--root DIR]``.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

import policy_common as common

NAME = "policy-dockerfile"
DOCKERFILE = "Dockerfile"
DOCKERIGNORE = ".dockerignore"
SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|KEY", re.I)
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


@dataclass
class Stage:
    image: str
    alias: str | None
    line: int
    instructions: list[tuple[int, str, str]] = field(default_factory=list)  # (line, KEYWORD, arguments)


def logical_lines(text: str) -> list[tuple[int, str]]:
    """``(first line number, instruction text)``: comments dropped, backslash continuations joined."""
    out, buffer, start = [], "", 0
    for number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if stripped.startswith("#"):  # a comment inside a continued instruction
            continue
        if not buffer:
            start = number
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
        else:
            out.append((start, (buffer + stripped).strip()))
            buffer = ""
    if buffer:
        out.append((start, buffer.strip()))
    return out


def parse_stages(text: str) -> list[Stage]:
    stages: list[Stage] = []
    for number, line in logical_lines(text):
        keyword, _, rest = line.partition(" ")
        keyword = keyword.upper()
        if keyword == "FROM":
            words = [w for w in rest.split() if not w.startswith("--")]
            alias = words[2] if len(words) >= 3 and words[1].upper() == "AS" else None
            stages.append(Stage(words[0] if words else "", alias, number))
        elif stages:
            stages[-1].instructions.append((number, keyword, rest.strip()))
    return stages


def declared_names(keyword: str, rest: str) -> list[str]:
    """Variable names set by an ``ARG`` or ``ENV`` instruction (``ENV A=1 B=2``, ``ENV A 1``, ``ARG A=1``)."""
    try:
        words = shlex.split(rest, comments=False)
    except ValueError:
        words = rest.split()
    if keyword == "ENV" and words and "=" not in words[0]:
        return words[:1]
    return [w.split("=", 1)[0] for w in words if not w.startswith("--")]


def check_dockerfile(text: str) -> list[str]:
    stages = parse_stages(text)
    if not stages:
        return [f"{DOCKERFILE}: no FROM instruction"]
    violations: list[str] = []
    aliases = set()
    for stage in stages:
        local = stage.image in aliases
        if not local:
            name = stage.image.split("@")[0].rpartition("/")[2]  # without registry and digest
            tag = name.partition(":")[2]
            if not DIGEST.search(stage.image):
                violations.append(f"{DOCKERFILE}:{stage.line}: FROM {stage.image} has no @sha256 digest")
            if tag == "latest" or ("@" not in stage.image and not tag):
                violations.append(f"{DOCKERFILE}:{stage.line}: FROM {stage.image} uses the tag latest (or no tag)")
        if stage.alias:
            aliases.add(stage.alias)
        for number, keyword, rest in stage.instructions:
            if keyword in ("ARG", "ENV"):
                for name in declared_names(keyword, rest):
                    if SECRET_NAME.search(name):
                        violations.append(f"{DOCKERFILE}:{number}: {keyword} {name} looks like a secret name")
            if keyword == "ADD" and re.search(r"(^|\s)https?://", rest, re.I):
                violations.append(f"{DOCKERFILE}:{number}: ADD of a URL (use COPY of a file whose hash is checked)")
    final = stages[-1]
    users = [(n, r) for n, k, r in final.instructions if k == "USER"]
    if not users:
        violations.append(f"{DOCKERFILE}: the final stage has no USER instruction")
    else:
        number, user = users[-1]
        if user.split(":")[0].strip().lower() in ("root", "0"):
            violations.append(f"{DOCKERFILE}:{number}: the final stage runs as root (USER {user})")
    checks = [(n, r) for n, k, r in final.instructions if k == "HEALTHCHECK"]
    if not checks or checks[-1][1].strip().upper() == "NONE":
        violations.append(f"{DOCKERFILE}: the final stage has no HEALTHCHECK")
    return violations


def check_dockerignore(text: str) -> list[str]:
    rules = [
        (n, line.strip())
        for n, line in enumerate(text.splitlines(), 1)
        if line.strip() and not line.strip().startswith("#")
    ]
    if not rules:
        return [f"{DOCKERIGNORE}: has no rules"]
    number, first = rules[0]
    if first not in ("*", "**"):
        return [f"{DOCKERIGNORE}:{number}: the first rule is {first!r}, not an ignore-all rule '*' (allowlist needed)"]
    return []


def check(root: Path) -> tuple[list[str], dict]:
    violations: list[str] = []
    for name in (DOCKERFILE, DOCKERIGNORE):
        if not (root / name).is_file():
            raise common.CheckError(f"{name} not found in {root}")
    dockerfile = (root / DOCKERFILE).read_text(encoding="utf-8")
    violations += check_dockerfile(dockerfile)
    violations += check_dockerignore((root / DOCKERIGNORE).read_text(encoding="utf-8"))
    stages = parse_stages(dockerfile)
    return violations, {"stages": [s.alias or s.image for s in stages], "from_lines": len(stages)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=common.REPO_ROOT)
    parser.add_argument("--json", type=Path, help="write a summary here")
    args = parser.parse_args(argv)
    try:
        violations, summary = check(args.root)
    except (common.CheckError, OSError) as exc:
        return common.cannot_run(NAME, exc)
    print(f"{NAME}: {summary['from_lines']} stages ({', '.join(summary['stages'])})")
    return common.finish(NAME, violations, summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
