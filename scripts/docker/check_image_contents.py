"""List what is inside the image and fail on anything that must not be there (P8a.5, Brief K1/K3, D-023).

Why a check of the file list and not of the Dockerfile: ``.dockerignore`` and ``COPY`` lines say what should
happen; this reads what did. The rules are an allowlist for ``/app`` (the only folder the project puts files in)
plus a few global bans:

* nothing under ``/app`` except the layout below: ``app/``, ``configs/*.yaml``, ``models/<run>/<released
  file>``, ``reports/metrics/*.json``, ``LICENSE`` and ``NOTICE``. So no ``data/``, no split lists, no images,
  no ``.git``;
* data tables and scan files (csv, parquet, npz, npy, dcm, nii) outside third-party packages, and the Kaggle /
  Hugging Face / SSH credentials by name, anywhere;
* pip, setuptools, wheel and ensurepip in the system python and in the venv;
* compilers, ``make``, ``git`` and ``uv`` anywhere on the usual binary paths;
* any ``libavfilter*.so``: the two ffmpeg findings that ``configs/docker/grype-ignore.yaml`` accepts are in libavfilter
  filters, and the written reason is that the opencv wheel does not ship that library. This rule turns that premise
  into a check: if a later wheel brings libavfilter, the smoke test fails and the entries must be decided again.

Run: ``python scripts/docker/check_image_contents.py --image IMAGE`` (uses ``docker create`` + ``docker
export``, streamed, no temporary files; the container is removed) or ``--list FILE`` (one path per line, as
``tar -t`` prints). Exit 0 = clean."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tarfile
from pathlib import Path

#: Paths under /app (relative, without leading slash). Everything not matched is an error.
APP_ALLOWED = (
    r"app",
    r"app/app",
    r"app/app/streamlit_app\.py",
    r"app/configs",
    r"app/configs/[A-Za-z0-9_.-]+\.yaml",
    r"app/models",
    r"app/models/[A-Z0-9-]+",
    r"app/models/[A-Z0-9-]+/(best\.pt|config\.yaml|calibration\.json|threshold\.json|postprocess\.json|seg_meta\.json)",
    r"app/reports",
    r"app/reports/metrics",
    r"app/LICENSE",
    r"app/NOTICE",
)
APP_ALLOWED_RE = [re.compile(f"^{p}$") for p in APP_ALLOWED]
REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_RULE = re.compile(r"^!reports/metrics/([A-Za-z0-9_.-]+\.json)$")


def shipped_metrics(dockerignore: Path = REPO_ROOT / ".dockerignore") -> set[str]:
    """The metrics files the image may carry: the ``!reports/metrics/X.json`` rules of ``.dockerignore`` (one list)."""
    lines = (line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines())
    return {m[1] for m in map(METRICS_RULE.match, lines) if m}


#: Data-table and scan formats. Banned everywhere except inside a third-party package (a Python package may ship
#: an unrelated ``metadata.parquet``). By format, not by file name: the project's split lists, manifests and any other
#: table or volume can only arrive through /app, which is an allowlist, and nothing of that kind may sit elsewhere.
DATA_SUFFIXES = (".csv", ".parquet", ".npz", ".npy", ".dcm", ".nii", ".nii.gz")
#: Credentials: banned everywhere, packages included.
SECRET_NAMES = frozenset(
    {"kaggle.json", ".env", ".netrc", ".git-credentials", "id_rsa", "id_ed25519", "credentials.json", ".pypirc"}
)
THIRD_PARTY = re.compile(r"(^|/)(site-packages|dist-packages)/")
#: Path fragments (regex on the whole relative path) that must not exist anywhere.
SITE = r"(usr/local/lib/python3\.11/site-packages|opt/venv/lib/python3\.11/site-packages)"
STDLIB = r"(usr/local/lib/python3\.11|opt/venv/lib/python3\.11)"
BIN = r"(usr/local/bin|opt/venv/bin|usr/bin|bin)"
FORBIDDEN_PATHS = (
    (r"(^|/)\.git(/|$)", "a .git folder"),
    (r"(^|/)\.kaggle(/|$)", "a Kaggle configuration folder"),
    (r"(^|/)\.cache/huggingface/token$", "a Hugging Face token"),
    (rf"^{STDLIB}/ensurepip(/|$)", "ensurepip (it bundles pip and setuptools wheels)"),
    (rf"^{SITE}/(pip|setuptools|wheel|pkg_resources|_distutils_hack)(/|$)", "pip, setuptools or wheel"),
    (rf"^{SITE}/(pip|setuptools|wheel)-[^/]+\.dist-info(/|$)", "pip, setuptools or wheel metadata"),
    (rf"^{BIN}/(pip[0-9.]*|wheel|easy_install[0-9.-]*)$", "a pip or wheel command"),
    (rf"^{BIN}/(uv|uvx)$", "uv"),
    (rf"^{BIN}/git(-[a-z-]+)?$", "git"),
    (
        rf"^{BIN}/(x86_64-linux-gnu-)?(gcc|g\+\+|cc|c\+\+|cpp|ld|as|make|clang|rustc|cargo)(-[0-9]+)?$",
        "a compiler or build tool",
    ),
    (r"^opt/venv/lib/python3\.11/site-packages/(pytest|_pytest|ruff|coverage|pre_commit)(/|$)", "a test or lint tool"),
    (
        r"(^|/)libavfilter[^/]*\.so(\.[0-9]+)*$",
        "libavfilter (the ffmpeg ignore entries in configs/docker/grype-ignore.yaml assume it is not in the image)",
    ),
)
FORBIDDEN_RE = [(re.compile(p), why) for p, why in FORBIDDEN_PATHS]


def normalise(name: str) -> str:
    """``./app/x/`` and ``/app/x`` -> ``app/x`` (tar listings differ in leading dots and trailing slashes)."""
    return name.removeprefix("./").lstrip("/").rstrip("/")


def check_paths(names: list[str], expected_weights: int = 3, metrics: set[str] | None = None) -> list[str]:
    """Problems found in a list of paths (empty = clean). Pure: no Docker, no files."""
    problems: list[str] = []
    seen_weights = 0
    allowed_metrics = shipped_metrics() if metrics is None else metrics
    for raw in names:
        path = normalise(raw)
        if not path:
            continue
        base = path.rsplit("/", 1)[-1]
        if path.startswith("app/reports/metrics/"):
            if base not in allowed_metrics:
                problems.append(f"/{path}: not one of the {len(allowed_metrics)} metrics files named in .dockerignore")
        elif path == "app" or path.startswith("app/"):
            if not any(rx.match(path) for rx in APP_ALLOWED_RE):
                problems.append(f"/{path}: not part of the allowed /app layout")
            elif path.endswith("/best.pt"):
                seen_weights += 1
        if base in SECRET_NAMES:
            problems.append(f"/{path}: forbidden file name ({base})")
        elif base.endswith(DATA_SUFFIXES) and not THIRD_PARTY.search(path):
            problems.append(f"/{path}: forbidden data file ({base})")
        problems += [f"/{path}: {why}" for rx, why in FORBIDDEN_RE if rx.search(path)]
    if seen_weights != expected_weights:
        problems.append(f"/app/models holds {seen_weights} best.pt files, expected {expected_weights}")
    return problems


def list_image(image: str) -> list[str]:
    """Paths of the image's file system: ``docker create`` + ``docker export``, streamed through ``tarfile``."""
    created = subprocess.run(["docker", "create", image], capture_output=True, text=True)
    if created.returncode != 0:
        raise RuntimeError(f"docker create failed: {created.stderr.strip()}")
    container = created.stdout.strip()
    try:
        export = subprocess.Popen(["docker", "export", container], stdout=subprocess.PIPE)
        assert export.stdout is not None
        with tarfile.open(fileobj=export.stdout, mode="r|") as archive:
            names = [member.name for member in archive]
        if export.wait() != 0:
            raise RuntimeError("docker export failed")
        return names
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--list", type=Path, help="file with one path per line")
    args = parser.parse_args(argv)
    try:
        names = list_image(args.image) if args.image else args.list.read_text().splitlines()
    except (OSError, RuntimeError, tarfile.TarError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    problems = check_paths(names)
    for line in problems:
        print(f"FORBIDDEN: {line}")
    print(f"image contents: {len(names)} paths, {'clean' if not problems else f'{len(problems)} problem(s)'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
