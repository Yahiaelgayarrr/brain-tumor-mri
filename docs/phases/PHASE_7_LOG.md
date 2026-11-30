# Phase 7 log — reproduction, consolidated results, README, release

Brief: `docs/phases/PHASE_7_BRIEF.md`. Fresh clone: `~/projects/btmri-repro`. The original clone `~/projects/brain-tumor-mri` is a
read-only reference for the whole phase.

## 2026-11-30 21:25 — P7.1: fresh clone, environment, raw data, released weights, `make reproduce` skeleton (R1, R8 skeleton)

**Starting point.** Commit `c27de8b` (= `origin/main`), `git describe` = `models-v1-4-gc27de8b`. Tags `p0`–`p5` and `models-v1`.
**Tag `p6` does not exist, locally or on origin** (noted, not created). The P6 log records the Director's acceptance, and commit
`c27de8b` says the no-tumor screenshot is still pending.

**Environment (R1).** `uv venv --python 3.11 .venv` (uv 0.13.7); `requirements-torch.txt` from the cu132 index; `requirements.txt`
constrained to the P1 freeze (see Local choices); `uv pip install -e . --no-deps`. Freeze: `reports/env/p7_repro_freeze.txt`;
package differences from `reports/env/pip_freeze_p1.txt` and the torch pin check are in `reports/metrics/p7_repro_env.json`
(`freeze_diff`, `torch_pins`); the only differing line is the editable-install path. `make env-check` passed (same file, `checks`).

**Raw data.** raw_source = **kaggle** (`btmri.data.download`). Every file matches the P1 sha256 manifest; the rebuilt manifest and
the zip have the P1 hashes (`reports/metrics/p7_repro_data.json` → `raw`). `data/raw` is now read-only. The original `data/raw`
holds one more file, an empty `.gitkeep` placeholder at its root, which is not part of the dataset.
The reference is the original clone's `data/processed/manifest.csv` (read only), accepted because its sha256 equals the
`data_manifest_hash` committed in `reports/metrics/p1_dataset_summary.json`.
The integrity check reads and decodes every raw file, official-test files included. No model, probe, prediction or metric touched
internal-test or official test.

**Weights.** `make models` downloaded the `models-v1` assets; all verified against `configs/models.yaml`
(`p7_repro_env.json` → `weights_download`, `disk`). The original `models/` was not used.

**`make reproduce`.** `.NOTPARALLEL`; stages `repro-data` → `repro-retrain` → `repro-weights` → `results` → `check-docs`, run by
`btmri.report.reproduce` (log `logs/reproduce_<timestamp>.log`, start/end and wall time per stage, stops at the first failure).
All five stages print NOT IMPLEMENTED and exit non-zero; a trial run stopped at `repro-data`.

**Tests without `data/processed`.** `pytest -q`: 573 passed, 16 failed, 5 errors, 110 skipped (`logs/p7_pytest.log`, names in
`logs/p7_pytest.xml`). All are caused by processed data that P7.2 builds:
- Failed: `test_baselines.py` (15 cases: `test_fit_scores_val_and_the_saved_model_reproduces_it` ×4,
  `test_majority_is_the_most_frequent_training_class`, `test_baseline_gate_needs_final_logs_one_row_and_refuses_a_second` ×4,
  `test_counterfactual_is_refused_before_anything_is_claimed`, `test_real_features_refuse_non_dev_rows_without_final` ×4,
  `test_real_features_of_dev_rows`) — missing `exclusions.csv` or `folds.csv`;
  `test_inference_guards.py::test_rotated_tumor_that_is_missed_gets_the_warning` — missing `folds.csv`.
- Errors: all 5 tests of `test_inference_parity.py` — missing `folds.csv`.
- Skipped: `test_app_smoke.py` (8; the message says "models/ or data/raw is absent", but both are present: the sample check needs
  `folds.csv`), `test_clusters_assigned.py` (5), `test_label_conflicts.py` (2), `test_no_test_in_train.py` (14),
  `test_p2_ct_screen.py` (4), `test_p2_data.py` (17), `test_p2_exclusions.py` (12), `test_p2_groups.py` (10),
  `test_p2_leakage.py` (13), `test_p2_probes.py` (8), `test_p2_standardize.py` (3), `test_p2_zeroing.py` (8), `test_probes.py` (2),
  `test_seg_train.py` (4).

**Files.** `src/btmri/report/{__init__,reproduce,repro_verify}.py`, `src/btmri/utils/env_check.py` (`--run-id`, `--out`), `Makefile`,
`tests/test_reproduce.py`, `reports/env/p7_repro_freeze.txt`, `reports/metrics/p7_repro_{env,data}.json`, `docs/03_EXPERIMENTS.md`.
**Decisions used.** D-002 (+A7), D-017, D-019, D-021 (+A22/A23).
**Local choices.**
- `requirements.txt` installed with `-c <P1 freeze without the -e, torch, torchvision lines>`
  (`grep -v -E '^(-e |torch==|torchvision==)' reports/env/pip_freeze_p1.txt`).
- `p7_repro_data.json` → `data_manifest_hash` is the hash of the manifest rebuilt in memory; `data/processed/manifest.csv` is not
  written until P7.2.
- `make env-check ENV_CHECK_ARGS="--run-id P7-ENV-001 --out reports/metrics/p7_repro_env.json"`, so the P0 record is not touched.
**Problems.**
- `requirements.txt` is unpinned. A dry run without constraints on 2026-11-30 chose newer versions than the P1 freeze (among them
  pandas 3.1.2 instead of 3.1.1). A stranger's clone would therefore not get the same environment from the two files alone. Open
  for the Sub-Director before the README quick start (R7).
- `btmri.data.download` also writes `data/processed/download_info.json`; it is the only file in `data/processed` now.
- The git hash in the P7 records is the starting commit with `git_dirty = true` (the P7.1 code was staged, not yet committed);
  `code_hash` ties them to this task's commit.
