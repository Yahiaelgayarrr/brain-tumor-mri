"""Turn a Grype JSON report into the severity table, a summary JSON and the CI gate (P8a.6; D-023, Brief K7).

Why a separate script and not ``grype --fail-on critical --only-fixed``: one scan gives every finding, and this script
reads it twice - the table shows the totals and the fixed-only counts side by side, the gate looks only at CRITICAL
findings that have a fix. Both come from one report, so they cannot disagree, and the logic is unit-tested
(``tests/test_grype_tools.py``) instead of living inside a third-party binary.

The gate fails (exit 1) on a finding with severity Critical, fix state ``fixed``, whose id (or a related CVE id) is not
in ``configs/docker/grype-ignore.yaml``. An ignored finding is still counted and listed; nothing is hidden. Exit 2: the
inputs cannot be trusted (unreadable report, invalid ignore file, report written by another Grype version than the pin).

Standard library plus PyYAML (through ``scripts/ci/policy/policy_grype_ignore.py``, the one reader of the ignore
file); no torch.
Run: ``python scripts/docker/grype_report.py --report grype.json --ignore configs/docker/grype-ignore.yaml ...``
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci" / "policy"))
import policy_grype_ignore as ignore_file  # noqa: E402

SEVERITIES = ("Critical", "High", "Medium", "Low", "Negligible", "Unknown")
# Grype's fix state for "a fixed version exists"; the others are not-fixed, wont-fix, unknown ("" = none given)
FIXED = "fixed"


def finding(match: dict) -> dict:
    """The few fields of one Grype match that the table, the gate and the log need."""
    vuln, artifact = match["vulnerability"], match["artifact"]
    severity = str(vuln.get("severity") or "Unknown").capitalize()
    if severity not in SEVERITIES:
        severity = "Unknown"
    fix = vuln.get("fix") or {}
    return {
        "id": vuln["id"],
        "ids": sorted(
            {
                ignore_file.normalize_id(i)
                for i in (vuln["id"], *(r["id"] for r in match.get("relatedVulnerabilities") or []))
            }
        ),
        "severity": severity,
        "fix_state": fix.get("state") or "none",
        "fix_versions": list(fix.get("versions") or []),
        "package": artifact["name"],
        "version": artifact["version"],
        "type": artifact["type"],
        "locations": [loc.get("path", "") for loc in (artifact.get("locations") or [])][:3],
    }


def summarize(report: dict, ignores: list[ignore_file.IgnoreEntry]) -> dict:
    """Counts per severity (found, fix available, ignored among them), the gate and the use of every ignore entry."""
    ignore_by_id = {e.id: e for e in ignores}
    findings = [finding(m) for m in report.get("matches") or []]
    counts = {s: {"found": 0, "fix_available": 0, "ignored": 0} for s in SEVERITIES}
    failing, used = [], {e.id: [] for e in ignores}
    for f in findings:
        hit = [i for i in f["ids"] if i in ignore_by_id]
        f["ignored_by"] = hit[0] if hit else None
        row = counts[f["severity"]]
        row["found"] += 1
        row["fix_available"] += f["fix_state"] == FIXED
        row["ignored"] += bool(hit)
        if hit:
            used[hit[0]].append({k: f[k] for k in ("id", "package", "version")})
        elif f["severity"] == "Critical" and f["fix_state"] == FIXED:
            failing.append(f)
    return {
        "n_findings": len(findings),
        "n_unique_ids": len({f["id"] for f in findings}),
        "counts": counts,
        "gate": {
            "rule": "fail on severity Critical with a fix available (fix state 'fixed'), unless the id is ignored",
            "failing": failing,
            "passed": not failing,
        },
        "ignored": [
            {
                "id": e.id,
                "reason": e.reason,
                "expires": e.expires.isoformat() if e.expires else None,
                "matched": used[e.id],
            }
            for e in ignores
        ],
    }


def render_markdown(summary: dict, meta: dict) -> str:
    """The severity table and the gate result, as GitHub-flavoured markdown (job summary and the local console)."""
    lines = [
        "### Vulnerability scan (Grype)",
        "",
        f"Image `{meta.get('image', '?')}` ({meta.get('distro', '?')}); Grype {meta.get('grype_version', '?')}, "
        f"database built {meta.get('db_built', '?')}.",
        "",
        "| severity | found | fix available | ignored (with a written reason) |",
        "|---|---:|---:|---:|",
    ]
    for severity in SEVERITIES:
        row = summary["counts"][severity]
        lines.append(f"| {severity} | {row['found']} | {row['fix_available']} | {row['ignored']} |")
    total = summary["counts"]
    lines.append(
        f"| **total** | **{summary['n_findings']}** | **{sum(r['fix_available'] for r in total.values())}** "
        f"| **{sum(r['ignored'] for r in total.values())}** |"
    )
    lines.append("")
    gate = summary["gate"]
    if gate["passed"]:
        lines.append("**Gate: passed** (no Critical finding with a fix, apart from the ignored ones).")
    else:
        lines.append(f"**Gate: FAILED** - {len(gate['failing'])} Critical finding(s) with a fix and no ignore entry:")
        lines.append("")
        lines.append("| id | package | version | fixed in | where |")
        lines.append("|---|---|---|---|---|")
        for f in gate["failing"]:
            where = f["locations"][0] if f["locations"] else ""
            fixed_in = ", ".join(f["fix_versions"]) or "?"
            lines.append(f"| {f['id']} | {f['package']} ({f['type']}) | {f['version']} | {fixed_in} | `{where}` |")
    if summary["ignored"]:
        lines += ["", "Ignore entries (`configs/docker/grype-ignore.yaml`):", ""]
        for e in summary["ignored"]:
            lines.append(
                f"- `{e['id']}` (expires {e['expires'] or 'never'}; {len(e['matched'])} finding(s)): {e['reason']}"
            )
    return "\n".join(lines) + "\n"


def read_db_built(path: Path | None) -> str:
    """Build time of the vulnerability database from ``grype db status -o json`` (``?`` when not given)."""
    if path is None or not path.is_file():
        return "?"
    return str(json.loads(path.read_text()).get("built", "?"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, help="Grype JSON (grype IMAGE -o json)")
    parser.add_argument("--ignore", type=Path, default=REPO_ROOT / ignore_file.IGNORE_FILE)
    parser.add_argument("--grype-version", help="the pinned version; the report must come from it")
    parser.add_argument("--grype-sha256", default="")
    parser.add_argument("--db-status", type=Path, help="grype db status -o json")
    parser.add_argument("--image", default="?")
    parser.add_argument("--image-id", default="")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--today", type=datetime.date.fromisoformat, default=None, help="for tests")
    args = parser.parse_args(argv)
    try:
        report = json.loads(args.report.read_text())
        ignores = ignore_file.load_ignore(args.ignore, args.today)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"grype_report: CANNOT RUN: {exc}", file=sys.stderr)
        return 2
    used = (report.get("descriptor") or {}).get("version")
    if args.grype_version and used != args.grype_version:
        print(
            f"grype_report: CANNOT RUN: the report was written by Grype {used}, the pin is {args.grype_version}",
            file=sys.stderr,
        )
        return 2
    summary = summarize(report, ignores)
    distro = report.get("distro") or {}
    meta = {
        "image": args.image,
        "image_id": args.image_id,
        "distro": f"{distro.get('name', '?')} {distro.get('version', '')}".strip(),
        "grype_version": used,
        "grype_archive_sha256": args.grype_sha256,
        "db_built": read_db_built(args.db_status),
    }
    markdown = render_markdown(summary, meta)
    print(markdown)
    if args.markdown_out:
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.json_out:
        args.json_out.write_text(json.dumps({**meta, **summary}, indent=2) + "\n", encoding="utf-8")
    return 0 if summary["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
