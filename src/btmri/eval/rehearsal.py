"""P3.6 rehearsal: the 18 ``--final`` evaluations and every report step, on fold-0 VALIDATION rows only.

``python -m btmri.eval.rehearsal``

Why: a ``--final`` evaluation is claimed in the log before any test row is read and cannot be repeated silently, so a crash half-way
is costly. Here the real models and the real code run end to end, with the fold-0 validation rows standing in for each test set, a
temporary test-set log and temporary outputs under logs/rehearsal/ (git-ignored). No test row, image or label is read and no number
produced here is reported anywhere.
"""

from __future__ import annotations

import json
import shutil

import pandas as pd

from btmri.data.datasets import fold_split
from btmri.eval import final_checks as C
from btmri.eval import final_figures
from btmri.eval import final_report as F
from btmri.eval import gate, plane_report, runner
from btmri.utils import run_meta
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import METRICS, REPORTS

N_BOOT = 20


def stand_in_rows(split: str, fold: int, final: bool) -> pd.DataFrame:
    """Fold-0 val rows shaped like the list of ``split`` (same columns as the real loaders give)."""
    rows = fold_split(0)[1]
    meta = pd.read_parquet(
        repo_path("data/processed/metadata.parquet"), columns=["basename", "split_group_all", "is_excluded"]
    )
    rows = rows.drop(columns=["split_group_all", "is_excluded"], errors="ignore").merge(
        meta, on="basename", how="left", validate="one_to_one"
    )
    if split == "official":
        rows.loc[rows.index[:10], "is_excluded"] = True
    return rows


def main() -> None:
    # the rehearsal runs before the code commit; its scratch records say "rehearsal" instead of a commit and pass the dirty-tree checks
    run_meta.git_state = runner.git_state = lambda: ("rehearsal", False)
    root = repo_path("logs/rehearsal")
    shutil.rmtree(root, ignore_errors=True)  # our own scratch outputs only
    paths = F.Paths(metrics=root / "metrics", predictions=root / "predictions", experiments_md=root / "log.md")
    paths.metrics.mkdir(parents=True)
    paths.predictions.mkdir()
    paths.experiments_md.write_text(
        f"{gate.HEADING}\n| date-time | run ID | model run evaluated | test set | reason | metrics JSON | approved by |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    models = sorted({r for r, _ in F.EXPECTED_PAIRS})
    for run_id in models:
        shutil.copy(METRICS / f"{run_id}_val.json", paths.metrics)
        shutil.copy(REPORTS / "predictions" / f"{run_id}_val.parquet", paths.predictions)
    env = runner.EvalEnv(
        experiments_md=paths.experiments_md,
        metrics_dir=paths.metrics,
        predictions_dir=paths.predictions,
        load_rows=stand_in_rows,
    )
    runner.run_eval(
        F.CLS_RUN,
        "val",
        env=runner.EvalEnv(
            experiments_md=paths.experiments_md, metrics_dir=paths.metrics, predictions_dir=paths.predictions
        ),
        tag="a15",
        n_boot=N_BOOT,
        counterfactual=True,
    )
    for run_id, split in F.EXPECTED_PAIRS:
        _, m = runner.run_eval(
            run_id,
            split,
            final=True,
            env=env,
            n_boot=N_BOOT,
            counterfactual=(run_id, split) == (F.CLS_RUN, "internal_test"),
        )
        print(f"rehearsal {run_id} as {split}: n={m['n']}, rules {list(m['rules'])}", flush=True)

    # plane report on the stand-in outputs
    plane_report.METRICS, plane_report.REPORTS = paths.metrics, root
    sections = {s: json.loads(json.dumps(plane_report.json_safe(plane_report.section(F.PLN_RUN, s)))) for s in F.SETS}
    write_metrics_json(
        paths.metrics / "p3_plane_eval.json",
        run_id="REHEARSAL",
        phase=3,
        task="REP",
        cfg={"seed": 42, "paths": {"manifest_csv": "data/processed/manifest.csv"}},
        metrics={"model_run_id": F.PLN_RUN, "sections": sections},
        artifacts=[],
        split="rehearsal",
    )

    cls_ids = F.predictions(paths, F.CLS_RUN, "official")
    flags = pd.Series((cls_ids["true_label"] != "no").to_numpy() & (cls_ids.index % 2 == 0), index=cls_ids["image_id"])
    F.write_summaries(paths, n_boot=N_BOOT, flags=flags)
    final_figures.make_figures(paths, out=root / "figures")
    runs = [C.recompute_run(paths, r, s) for r, s in F.EXPECTED_PAIRS]
    C.test_log_check(paths, runs)
    C.checkpoint_check(paths, runs)
    C.red_flags(paths)
    C.fitted_on_val_check(runs)
    print(
        "recomputed numbers per run:",
        sum(r["numbers_recomputed"] for r in runs),
        "| counterfactual:",
        C.recompute_counterfactual(paths),
    )
    print("REHEARSAL OK ->", root)


if __name__ == "__main__":
    main()
