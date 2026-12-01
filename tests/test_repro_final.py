"""P7.9 (R8): the end-to-end record is built from the run's log and committed files; the README quotes it."""

import json

import pytest

from btmri.report import repro_final as F
from btmri.utils.paths import REPO_ROOT


def log(codes=None, tail="all stages passed"):
    codes = codes or [0] * len(F.STAGES)
    inner = "=== p1-reproduce: end 2026-12-01T01:47:56+02:00  wall=352.7s  exit=0\nreproduce end X  wall=9.0s  all stages passed\n"
    body = "".join(
        f"=== {n}: end 2026-12-01T01:42:07+02:00  wall={i + 1}.5s  exit={c}\n"
        for i, (n, c) in enumerate(zip(F.STAGES, codes))
    )
    return inner + body + f"reproduce end 2026-12-01T02:40:06+02:00  wall=31.5s  {tail}\n"


def test_parse_log_takes_the_outer_chain_only():
    run = F.parse_log(log())
    assert list(run["stages"]) == list(F.STAGES) and run["total_wall_s"] == 31.5 and run["all_exit_0"]
    assert run["stages"]["raw"] == {"wall_s": 1.5, "exit_code": 0}


def test_a_failed_or_missing_stage_is_not_a_pass():
    assert not F.parse_log(log([0, 0, 1, 0, 0, 0, 0]))["all_exit_0"]
    with pytest.raises(ValueError):
        F.parse_log(log().replace("=== results: end", "=== results: start"))


def test_volatile_keys_are_ignored_and_a_value_change_is_not():
    old = {"timestamp": "a", "metrics": {"wall_s": 1, "dice": 0.5}}
    new = {"timestamp": "b", "metrics": {"wall_s": 2, "dice": 0.5}}
    assert F.classify("x.json", old, new)["equal_without_named_exceptions"]
    new["metrics"]["dice"] = 0.6
    result = F.classify("x.json", old, new)
    assert not result["equal"] and result["value_changes"] == [{"key": "metrics.dice", "head": 0.5, "run": 0.6}]


def test_named_exceptions_apply_only_to_their_file_and_shape():
    rel = "reports/metrics/p7_repro_data.json"
    old, new = {"metrics": {"processed": {"semantic_diff": {}}}}, {"metrics": {"processed": {}}}
    assert F.classify(rel, old, new)["equal"] and not F.classify("other.json", old, new)["equal"]
    old["metrics"]["processed"]["semantic_diff"] = {"metadata.parquet": "differs"}
    assert not F.classify(rel, old, new)["equal"]


def test_only_one_more_set_of_reproduction_rows_is_accepted():
    row = "| {} | P7-REP-004 · m{} | reproduction (E-P7) |"
    old = "\n".join(row.format("00:31", i) for i in range(F.N_TEST_ROWS))
    new = old + "\n" + "\n".join(row.format("02:39", i) for i in range(F.N_TEST_ROWS))
    assert F.rows_ok(F.check_test_rows(old, new))
    assert not F.rows_ok(F.check_test_rows(old, new + "\n| 02:40 | P3 | final evaluation |"))
    assert not F.rows_ok(F.check_test_rows(old, old))


def test_committed_record_and_readme_agree():
    m = json.loads(F.OUT.read_text())["metrics"]
    assert m["pass"] and m["n_files_equal"] == m["n_files_compared"] and m["results_md"]["identical"]
    assert all(not f["value_changes"] for f in m["files"].values())
    assert abs(sum(s["wall_s"] for s in m["stages"].values()) - m["total_wall_s"]) < 1.0
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for name, stage in m["stages"].items():
        line = next(ln for ln in readme.splitlines() if ln.startswith(f"| `{name}` |"))
        assert line.endswith(f"| {stage['wall_s']} |")
    assert f"| {m['total_wall_s']} |" in readme and "## Reproducibility" in readme and "Exploratory, post-hoc" in readme
