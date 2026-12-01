"""Fixtures of the model contract (P8a.4): the synthetic cases run once through the command-line code path on CPU
(fp32).

Weights come from ``$BTMRI_MODELS_DIR`` or ``models/``; without them the tests that need models are skipped (locally) -
CI downloads the pinned release first, so a skip there would be a failure of the setup, not of the contract.
The session writes ``reports/ci/contract_report.json`` (git-ignored) and prints the same numbers.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from contract_report_state import REPORT

from btmri.about import resolve_models_dir
from btmri.contract import golden
from btmri.contract.synthetic import CASES
from btmri.utils.paths import REPO_ROOT

REPORT_PATH = REPO_ROOT / "reports" / "ci" / "contract_report.json"


def weights_present(directory: Path) -> bool:
    return all((directory / run / "best.pt").is_file() for run in {k.split("/")[0] for k in golden.release_files()})


@pytest.fixture(scope="session")
def models_dir() -> Path:
    directory = resolve_models_dir()
    if not weights_present(directory):
        pytest.skip(f"released weights not found in {directory} (make contract downloads them)")
    os.environ["BTMRI_MODELS_DIR"] = str(directory)
    return directory


@pytest.fixture(scope="session")
def observed(models_dir: Path) -> dict[str, dict]:
    """{case name: CLI record or error object}, each case run once."""
    start = time.perf_counter()
    out = {case.name: golden.run_case(case, models_dir) for case in CASES}
    REPORT["run_all_cases_s"] = round(time.perf_counter() - start, 2)
    return out


@pytest.fixture(scope="session", autouse=True)
def contract_report(request: pytest.FixtureRequest):
    """After the session: write the report and print the largest deviation and the smallest Dice."""
    yield
    cases = REPORT["cases"]
    if not cases:
        return
    devs = [c["max_prob_dev"] for c in cases.values()]
    dices = [c["dice"] for c in cases.values() if c["dice"] is not None]
    REPORT.update(
        {
            "n_cases": len(cases),
            "max_prob_dev": max(devs),
            "min_dice": min(dices) if dices else None,
            "tolerances": {"prob_atol": golden.PROB_ATOL, "min_dice": golden.MIN_DICE},
            "weights_sha256_ok": REPORT.get("weights_sha256_ok"),
        }
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(REPORT, indent=2) + "\n")
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    line = (
        f"model contract: {REPORT['n_cases']} cases, max probability deviation {REPORT['max_prob_dev']:.2e} "
        f"(atol {golden.PROB_ATOL}), min Dice {REPORT['min_dice']} (>= {golden.MIN_DICE}); report: {REPORT_PATH}"
    )
    if reporter is not None:
        reporter.write_line(line)
    else:
        print(line)
