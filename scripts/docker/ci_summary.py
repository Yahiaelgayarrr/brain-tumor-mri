"""The job-summary table of the container build job (P8a.6, D-023, K5/K6/K7): numbers copied from the smoke report.

Reads ``reports/ci/docker_smoke.json`` (written by ``scripts/docker/smoke.sh``) and ``configs/docker_budget.yaml``
and prints markdown: image size against the budget (both measures; the layer sum is the one that is enforced), cold
start, CPU latency first / median / p95, golden agreement, contents check, uid and capabilities. Nothing is computed
or typed here: a value that is missing is shown as ``n/a`` (the smoke test failed before it was measured).
Needs PyYAML (the tools requirements). Run: ``python scripts/docker/ci_summary.py [--smoke FILE] [--budget FILE]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MB = 1_000_000
NO_REPORT = (
    "### Container smoke test\n\nNo smoke report was written: the smoke test failed before the end. See the step log.\n"
)


def dig(doc: object, *path: str) -> object:
    """``doc[a][b]...`` or ``None`` when any step is missing."""
    for key in path:
        if not isinstance(doc, dict) or key not in doc:
            return None
        doc = doc[key]
    return doc


def fmt(value: object, unit: str = "") -> str:
    if isinstance(value, float):
        value = round(value, 1)  # milliseconds and seconds are shown to a tenth; the JSON keeps every digit
    return "n/a" if value is None else f"{value}{unit}"


def megabytes(n: object) -> str:
    return "n/a" if not isinstance(n, int) else f"{n:,} bytes ({n / MB:,.1f} MB)"


def render(smoke: dict | None, budget: dict) -> str:
    """The markdown of the summary; ``smoke`` is ``None`` when the smoke test never wrote its report."""
    if smoke is None:
        return NO_REPORT

    def g(*path: str, unit: str = "") -> str:
        return fmt(dig(smoke, *path), unit)

    layer, limit = dig(smoke, "size", "layer_sum_bytes"), budget["budget_bytes"]
    verdict = "n/a" if not isinstance(layer, int) else ("within" if layer <= limit else "OVER")
    lat = ("contract", "latency")
    rows = [
        (
            "image size, sum of the layers (enforced)",
            f"{megabytes(layer)}: **{verdict}** the budget of {megabytes(limit)}",
        ),
        ("image size, `docker image inspect .Size` (information)", megabytes(dig(smoke, "size", "inspect_size_bytes"))),
        (
            "cold start",
            f"first health answer {g('cold_start', 'first_health_answer_s', unit=' s')}, "
            f"Docker status healthy {g('cold_start', 'docker_healthy_s', unit=' s')}",
        ),
        (
            "`btmri predict` latency, wall clock (first / median / p95)",
            f"{g(*lat, 'first_call_wall_ms')} / {g(*lat, 'wall_ms', 'median')} / {g(*lat, 'wall_ms', 'p95')} ms",
        ),
        (
            "pipeline time inside the CLI (first / median / p95)",
            f"{g(*lat, 'first_call_pipeline_ms')} / {g(*lat, 'pipeline_ms', 'median')} / "
            f"{g(*lat, 'pipeline_ms', 'p95')} ms",
        ),
        (
            "golden file",
            f"{g('contract', 'n_cases')} cases, all agree: {g('contract', 'all_ok')}; "
            f"max probability deviation {g('contract', 'max_prob_dev')} "
            f"(atol {g('contract', 'tolerances', 'prob_atol')}), "
            f"min Dice {g('contract', 'min_dice')} (limit {g('contract', 'tolerances', 'min_dice')})",
        ),
        ("image contents", g("contents", "summary")),
        (
            "user and capabilities",
            f"uid {g('hardening', 'uid')}, gid {g('hardening', 'gid')}, CapEff {g('hardening', 'cap_eff')}, "
            f"NoNewPrivs {g('hardening', 'no_new_privs')}",
        ),
        ("network", f"run with `--network none`; outbound connection blocked: {g('hardening', 'outbound_blocked')}"),
        (
            "labels = `btmri about` = configs",
            f"{len(smoke.get('labels') or {})} labels agree (the smoke test fails otherwise)",
        ),
    ]
    lines = [
        "### Container smoke test",
        "",
        f"Image `{smoke.get('image', '?')}`, commit `{str(smoke.get('git_sha', '?'))[:12]}`, "
        f"flags: `{smoke.get('flags', '?')}`.",
        "",
        "| check | result |",
        "|---|---|",
    ]
    return "\n".join(lines + [f"| {name} | {value} |" for name, value in rows]) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", type=Path, default=REPO_ROOT / "reports" / "ci" / "docker_smoke.json")
    parser.add_argument("--budget", type=Path, default=REPO_ROOT / "configs" / "docker_budget.yaml")
    args = parser.parse_args(argv)
    smoke = json.loads(args.smoke.read_text()) if args.smoke.is_file() else None
    sys.stdout.write(render(smoke, yaml.safe_load(args.budget.read_text())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
