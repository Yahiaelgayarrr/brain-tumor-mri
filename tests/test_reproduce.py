"""P7: the ``make reproduce`` chain and the fresh-clone comparison helpers."""

import shlex
import subprocess
import sys

import pandas as pd

from btmri.report.repro_verify import compare_manifests, freeze_diff
from btmri.report.reproduce import run_stages
from btmri.utils.paths import REPO_ROOT

STAGES = ["raw", "models", "repro-data", "repro-retrain", "repro-weights", "results", "check-docs STRICT=1"]


def test_reproduce_lists_the_seven_stages_in_order():
    out = subprocess.run(["make", "-n", "reproduce"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    line = next(ln for ln in out.splitlines() if "btmri.report.reproduce" in ln)
    assert shlex.split(line.split("btmri.report.reproduce")[1]) == STAGES
    makefile = (REPO_ROOT / "Makefile").read_text()
    assert "\n.NOTPARALLEL:" in makefile
    assert all(f"\n{stage.split()[0]}:" in makefile for stage in STAGES)


def test_runner_stops_at_the_first_failing_stage_and_logs(tmp_path):
    fake_make = (sys.executable, "-c", "import sys; print('ran', sys.argv[1]); sys.exit(sys.argv[1] == 'b')")
    log = tmp_path / "run.log"
    assert run_stages(["a", "b", "c"], log, make=fake_make, cwd=tmp_path) == 1
    text = log.read_text()
    assert "ran a" in text and "ran b" in text and "ran c" not in text
    assert "FAILED at b" in text and "wall=" in text


def test_runner_passes_stage_variables_to_make(tmp_path):
    fake_make = (sys.executable, "-c", "import sys; print(sys.argv[1:])")
    log = tmp_path / "run.log"
    assert run_stages(["check-docs STRICT=1"], log, make=fake_make, cwd=tmp_path) == 0
    assert "['check-docs', 'STRICT=1']" in log.read_text()


def test_compare_manifests_by_hand():
    ref = pd.DataFrame({"rel_path": ["a", "b", "c"], "sha256": ["1", "2", "3"]})
    new = pd.DataFrame({"rel_path": ["a", "b", "d"], "sha256": ["1", "9", "4"]})
    got = compare_manifests(ref, new)
    assert (got["n_files"], got["n_match"], got["n_mismatch"], got["n_missing"], got["n_extra"]) == (3, 1, 1, 1, 1)
    assert (got["mismatch"], got["missing"], got["extra"]) == (["b"], ["c"], ["d"])


def test_freeze_diff_ignores_only_the_editable_path():
    got = freeze_diff(["-e file:///a", "x==1", "y==2"], ["-e file:///b", "x==1", "y==3"])
    assert got["n_package_differences"] == 2 and got["only_in_new"] == ["y==3"]
    assert freeze_diff(["-e file:///a", "x==1"], ["-e file:///b", "x==1"])["n_package_differences"] == 0
