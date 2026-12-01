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

## 2026-11-30 22:30 — P7.2: data pipeline rebuild and processed-data comparison (R2) — STATUS: BLOCKED (one class-A difference)

**Reference first.** `reports/metrics/p7_processed_reference.json` was written from the original clone's `data/processed` (read only)
before any rebuild (compare its `timestamp` with `p7_repro_data.json` → `metrics.rebuild.started`). Every hash an earlier phase
committed matches the original files (`metrics.recorded_hash_checks`), including `data_manifest_hash` of P3-CLS-006, P3-PLN-002 and
P4-SEG-005.
**The 20:54 timestamps.** `exclusions.csv` and `metadata.parquet` of the original were rewritten at 20:54 on 2026-11-30 with identical
bytes: `exclusions.csv` equals the P2.7 hash and `metadata.parquet` equals the hash P5-LOC-003 recorded at 00:52 that day. Cause
(inferred, not logged): the P6 acceptance `pytest` run; `test_builder_is_idempotent` calls `exclusions.run()` on the real data, which
writes both files in that order. P3/P4 recorded only the manifest hash, not the metadata hash.

**Pipeline order used.** `make p1-reproduce` → `make ct-scores` → `make p2-reproduce`. No official-test audit target was run.
**Committed records used instead of interactive steps.** `configs/ct_review.yaml` (CT verdicts; rounds 1–3 not replayed);
`p2_ct_candidates.json` and `p2_split_groups.json` history blocks read by `ct_closure` / `split_groups*`;
`p2_reproducibility_check.json` as the "before" hashes of `p2-snapshot`; the verdict figures and reports of P1/P2.
**CT screen.** `ct_scores.parquet` recomputed from raw is byte-identical; exclusions, the 67 CT ids and the closure table match
(`p7_repro_data.json` → `metrics.ct_screen`).

**Result** (`p7_repro_data.json` → `metrics.processed`). All CSVs, the three crop folders and all class-B files are byte-identical.
`metadata.parquet` differs: same 90 columns, values and dtypes, 11 positions in another order; a temporary reordered copy has the
original sha256 (`semantic_diff`). Reason: `resolution_reference` assigns `orig_crop_side_px` / `orig_side_bin` in place. A single pass
from raw appends them last; the original kept them before the zeroing columns because later re-runs of the chain moved the zeroing,
group and split columns behind them. Nothing was changed to force a match.
**Rewritten evidence.** The chains' regenerated tracked files were copied to `logs/p7_rebuild_reports/`, compared and restored;
verdicts in `metrics.evidence_json_comparison`. The two JSONs that differ are the P1/P2 check files themselves.

**Problems and fixes** (`p2-reproduce` had never run on an empty `data/processed`; no parameter or output value changed):
1. `ct_scores.parquet` is needed by the first `exclusions` step → new `btmri.preprocessing.ct_scores_only` (`make ct-scores`), which
   calls the committed functions with the P2.3d state (original exclusions, review rounds 1–2).
2. `p2-snapshot` hashed files that did not exist → falls back to the committed P2.7 hashes.
3. `zero_background --stage safety` needs `role` → moved after `splits` in `p2-reproduce` (it writes only `p2_zeroing.json`).
4. `zero_background --stage apply` drew its review figure from `role` → figure skipped when the column is absent (found by a first
   rebuild attempt that stopped there; its output is in `data/processed_prev_20261130_214720/`, git-ignored).

**Tests.** `pytest -q`: 713 passed, 0 skipped (`logs/p7_pytest_p72.log`), including everything that failed in P7.1; `data/processed`
hashes were the same before and after. Tests added after that run were run separately (`tests/test_repro_data.py`).
**Wall time.** `p7_repro_data.json` → `metrics.rebuild.wall_s`.
**`make repro-data`** exits non-zero while the difference stands, so `make reproduce` does not yet get past this stage.
**Local choices.** Reference also stores the original CT scores per image (comparison works without the original clone);
`ORIGINAL=<dir>` is optional, for the semantic diff; `wip:` commits before the rebuild so the records show a clean tree.
**Decisions used.** D-004 (+A9/A12), D-005, D-006, D-017, D-018 (+A9/A14/A16), D-019 (+A10/A11).

## 2026-11-30 23:00 — P7.2-fix1: deterministic metadata column order, clean rebuild from raw (R2) — STATUS: PARTIAL (R2 PASS; cleanup pending)

**Decision.** Sub-Director option A: fix the column order in code, no value change.
**Cause.** `resolution_reference` assigned `orig_crop_side_px` / `orig_side_bin` in place: an existing column kept its position, a new
one went last.
**Finding.** The original `metadata.parquet` layout depended on run history: it came from later re-runs of the chain on an existing
table, so a single pass from raw could not produce the same bytes although every value matched.
**Done.** `place_resolution_columns` writes the two columns before `processed_z_path` whether or not they exist. The canonical column
list was added to `p7_processed_reference.json` (`metrics.metadata_columns`, only after the original file's hash was re-checked).
Tests: canonical order from three starting layouts, byte-identical second write, and the real table against the reference hash.
**Test hygiene.** Two tests wrote into `data/processed`: `test_p2_exclusions.py::test_builder_is_idempotent` (`exclusions.csv`,
`metadata.parquet`; the 20:54 timestamps) and `test_p2_standardize.py::test_idempotent_png_bytes_on_sample` (sample crop PNGs).
Both now write to `tmp_path`. After the full run no file under `data/processed` was newer than a marker set before it (checked by hand,
`find -newer`). The original clone keeps the old tests: running `pytest` there still rewrites those files with the same bytes.
**Rebuild.** `make repro-data FORCE=1` from raw: PASS (`p7_repro_data.json` → `metrics.pass`, `metrics.processed`, `metrics.ct_screen`,
`metrics.rebuild.wall_s`); the semantic diff is empty (before the fix: column order only, no value or dtype).
**Cleanup NOT done.** The command that would delete `data/processed_prev_20261130_214720/` and `data/processed_prev_20261130_222323/`
was denied by the permission check, so both folders are still there (git-ignored copies of this clone's earlier builds).
**Tests.** `pytest -q`: 719 passed, 0 skipped (`logs/p7_pytest_p72fix1.log`).
**Left open (P8).** `zero_background --stage apply` drops and re-appends its two columns, so running `make zero-background` alone on a
built table moves them last (values unchanged; the full chain is not affected).
**Decisions used.** D-004 (+A12), D-017, D-019.

## 2026-11-30 23:10 — P7.3: retraining the final models from scratch (R3) — STATUS: launched (results pending)

**What it is.** Retraining from scratch means running each released recipe again from the ImageNet weights, to see whether the
recipe, not only the saved file, gives a comparably good model. Fold-0 validation only; no reported number changes.

**Done.** `make repro-retrain` (`btmri.report.repro_retrain`): gate (R2 PASS, five processed files re-hashed), dev-only assert on the
loader rows, then P7-CLS-001 (from P3-CLS-006) → P7-PLN-001 (from P3-PLN-002) → P7-SEG-001 (from P4-SEG-005), one process each, then
val metrics, temperature, A15 check, min-area, guard threshold and the tolerance table (`reports/metrics/p7_repro_retrain.json`,
run P7-REP-003).
**Recipes.** The released `models/<run_id>/config.yaml` (sha256 equal to `configs/models.yaml`), no difference from the committed
`reports/metrics/<run_id>.json` config; seed 42, fold 0, original determinism flags (segmenter: off). The current base configs differ
from two released recipes (P3-CLS-006: `model.name`; P4-SEG-005: `label`, `loss.name`, `train.include_empty`) because those runs were
launched with overrides; the released values are used.
**Code changes (no training behaviour changed).** The trainers accept a fixed `P7-*` run ID (any other ID is refused, so a released
folder cannot be written); the phase written in a JSON follows the run ID; `seg_postprocess.load_val` takes the predictions folder.
**Tolerance rows.** Each is compared with its original val record; macro-F1 and Dice have two rows each (argmax and A15 rule;
min_area 0 and chosen min_area). "Equal" rows (min-area, guard t) show OUTSIDE if different; the explanation is written with the results.
**Smoke.** `make repro-retrain SMOKE=1` (1-epoch configs, IDs `P7-*-901` under `logs/p7_smoke/`) ran the whole chain to the JSON with
exit 0; its values are not results. The scratch folder was deleted (console copy: `logs/p7_retrain_smoke.log`).
**Local choices.** P7 predictions go to `models/P7-*/preds/` (git-ignored), not `reports/predictions/`; the catch-rate part of the
guard sweep is skipped (the A21 rule uses only the false-warning rate); the new threshold file lists argmax as the only secondary rule.
**Note for R8.** R3 reads the released configs, so on a fresh clone `make models` must run before `make reproduce`.
**Files.** `Makefile`, `src/btmri/report/repro_retrain.py`, `src/btmri/train/{runs,classify,segment}.py`,
`src/btmri/eval/{runner,seg_runner,seg_postprocess}.py`, `tests/test_repro_retrain.py`.
**Decisions used.** D-008, D-010 (+A12), D-011 (+A15), D-013 (+A17), D-014, D-017, D-020 (+A21/A23); L1, L9.

## 2026-11-30 23:44 — P7.4: retrain results, val tolerance table (R3) — STATUS: PARTIAL (R3 PASS; scratch-copy cleanup denied)

**Run state.** `logs/p7_repro_retrain.log` ends with "all stages finished"; no retrain process was left running.

**Result** (generated from `reports/metrics/p7_repro_retrain.json`; fold-0 val only; 8 PASS, 0 OUTSIDE, 0 FAR OUTSIDE).

| metric | original | original path | retrain | Δ | band | 2× band | verdict |
|---|---|---|---|---|---|---|---|
| classifier val macro-F1 (argmax) | 0.9639 | `reports/metrics/P3-CLS-006_val.json` | 0.9639 | 0 | ±0.01 | ±0.02 | PASS |
| classifier val macro-F1 (A15 rule) | 0.9653 | `reports/metrics/P3-CLS-006_val_a15.json` | 0.9653 | 0 | ±0.01 | ±0.02 | PASS |
| plane val accuracy | 0.9974 | `reports/metrics/P3-PLN-002_val.json` | 0.9974 | 0 | ±0.005 | ±0.01 | PASS |
| seg val mean Dice (min_area 0) | 0.8571 | `reports/metrics/P4-SEG-005_val_seg.json` | 0.8571 | 0 | ±0.01 | ±0.02 | PASS |
| seg val mean Dice (chosen min_area) | 0.8575 | `reports/metrics/p4_postprocess.json` | 0.8575 | 0 | ±0.01 | ±0.02 | PASS |
| temperature T | 0.7758 | `reports/metrics/p3_calibration.json` | 0.7758 | 0 | ±0.05 | ±0.1 | PASS |
| seg min_area (px) | 42 | `reports/metrics/p4_postprocess.json` | 42 | 0 | ±0 | ±0 | PASS |
| guard threshold t | 0.3000 | `reports/metrics/p6_guard_threshold.json` | 0.3000 | 0 | ±0 | ±0 | PASS |

No row is OUTSIDE, so no row needs an explanation. No reported number changes; the headline stays with the released P3/P4 weights.

**Why the differences are exactly zero.** An exact zero could also come from reading the original files, so it was checked
separately (new step `repro_retrain review`, also run by `make repro-retrain`; `reports/metrics/p7_repro_retrain.json` → `metrics.exact_match`).

| run | source run | tensors differing | epochs (original / retrain) | history equal except timing | shared val prediction columns equal | deterministic algorithms (original / retrain) |
|---|---|---|---|---|---|---|
| P7-CLS-001 | P3-CLS-006 | 0 of 320 | 14 / 14 | True | True | True / True |
| P7-PLN-001 | P3-PLN-002 | 0 of 360 | 30 / 30 | True | True | True / True |
| P7-SEG-001 | P4-SEG-005 | 0 of 278 | 44 / 44 | True | True | False / False |

Segmenter val masks: 0 of 785 stored arrays differ. The min-area sweep and the guard false-warning table equal the
originals row for row (`metrics.selection_curves_equal`). The original classifier tables have extra `cf_*` / `pred_t_rule` columns that a
val retrain does not produce. Earlier same-seed repeats were also exact: classifier max |Δlogit| 0.0 (`reports/metrics/p3_cv_replicates.json`),
segmenter with deterministic algorithms off |Δ mean Dice| 0.0 (`reports/metrics/p4_seg_replicate.json`).

**What this does not show.** Same machine, same environment, same seed: it shows the recipe repeats, not that it is insensitive to the
seed. For the P4-SEG-005 recipe, val mean Dice by seed is 42: 0.8571, 0: 0.8279, 1: 0.8544 (std 0.0162;
`reports/metrics/p4_seed_variance.json`), a spread wider than the ±0.010 band. A retrain with another seed could fall outside it.
Nothing was run on another GPU or torch build.

### LEAKAGE CHECK (L8)
| accuracy on fold-0 val (retrain) | value | ≥ 0.99 | JSON |
|---|---|---|---|
| classifier derived binary accuracy (argmax) | 0.9949 | yes | `reports/metrics/p7_repro_retrain.json` |
| classifier derived binary accuracy (a15_rule) | 0.9962 | yes | `reports/metrics/p7_repro_retrain.json` |
| classifier 4-class accuracy (argmax) | 0.9630 | no | `reports/metrics/p7_repro_retrain.json` |
| classifier 4-class accuracy (a15_rule) | 0.9643 | no | `reports/metrics/p7_repro_retrain.json` |
| segmenter mask-derived accuracy (min_area 0) | 0.9923 | yes | `reports/metrics/p7_repro_retrain.json` |
| segmenter mask-derived accuracy (chosen min_area) | 0.9936 | yes | `reports/metrics/p7_repro_retrain.json` |

The derived tumor / no-tumor accuracy reaches 0.99; 4-class accuracy and mean Dice do not trigger; the plane model is exempt. The
retrained models are tensor-for-tensor the released ones, so these are the validation values already discussed in `PHASE_3_LOG.md`
(P3 LEAKAGE CHECK, extended) and `PHASE_4_REPORT.md` §3.12, not new evidence. **What overlap exists:** training and fold-0 val are
separated by split groups (`p2_splits.json`; `tests/test_p2_leakage.py` passes) and the retrain asserts dev rows only. **Source confound**
(likely explanation, not proven): no-tumor images come from a different source than tumor images, so these values are not clinical
detection performance. The recompute's first record of the red flag covered only 4-class accuracy and Dice; the review step adds the
derived values.

**Unchanged.** 10 released model files match `configs/models.yaml` (sha256); no tracked P0–P6 file under `reports/` or `configs/` changed;
`test_sets_read` = False.
**Cleanup NOT done.** Deleting `data/processed_prev_20261130_214720/` and `data/processed_prev_20261130_222323/` was approved in the task
but denied again by the permission check; both folders are still there (git-ignored). The original clone was not touched.
**Tests.** `pytest -q`: 739 passed (`logs/p7_pytest_p74.log`); no file under `data/processed` was rewritten.
**Files.** `src/btmri/report/repro_retrain.py` (review step), `tests/test_repro_retrain.py`, `Makefile`, `reports/metrics/P7-*.json`,
`reports/metrics/p7_repro_retrain.json`, `docs/03_EXPERIMENTS.md`. `06_RUBRIC_MAP.md` has no R3 row, so it is unchanged.
**Local choices.** FAR OUTSIDE for an "equal" row (band 0) = any difference. The review record notes `git_dirty` = True: it ran before
this commit.
**Decisions used.** D-011 (+A15), D-013 (+A17), D-017, D-020 (+A21/A23); L1, L8.

## 2026-12-01 00:35 — P7.5: released-weights verification (R4) — STATUS: DONE (18/18 EXACT)

**What was done.** `make repro-weights` (new: `btmri.report.repro_weights`): sha256 check of `models/` (10 files verified, 0 downloaded),
then the released checkpoints recomputed the committed files of P3-CLS-006, P3-PLN-002, P4-SEG-005 and P5-XAI-002/003 with the
evaluation's own loaders, bf16 autocast, batch sizes (cls 32, plane 32, seg 16, Grad-CAM 16) and image order. All five val comparisons ran
before any test set. New predictions only under `logs/p7_r4_preds/`. Intuition: equal outputs show the saved per-image results came from
these weights.

**Result** (generated from `reports/metrics/p7_repro_weights.json`; run code `cbcbfdb`, clean at start).

| model | set | n | equality | verdict | wall (s) |
|---|---|---|---|---|---|
| classifier | val | 784 | max abs Δp 0; max abs Δlogit 0; argmax equal 784/784; other columns differing 0 | EXACT | 6.9 |
| classifier | val_a15 | 784 | max abs Δp 0; max abs Δlogit 0; argmax equal 784/784; A15 equal 784/784; other columns differing 0 | EXACT | 4.8 |
| classifier | internal_test | 979 | max abs Δp 0; max abs Δlogit 0; argmax equal 979/979; A15 equal 979/979; other columns differing 0 | EXACT | 5.6 |
| classifier | official | 1000 | max abs Δp 0; max abs Δlogit 0; argmax equal 1000/1000; A15 equal 1000/1000; other columns differing 0 | EXACT | 2.4 |
| classifier | clean_t1 | 424 | max abs Δp 0; max abs Δlogit 0; argmax equal 424/424; A15 equal 424/424; other columns differing 0 | EXACT | 1.5 |
| classifier | clean_t2 | 294 | max abs Δp 0; max abs Δlogit 0; argmax equal 294/294; A15 equal 294/294; other columns differing 0 | EXACT | 1.5 |
| plane | val | 783 | max abs Δp 0; max abs Δlogit 0; argmax equal 783/783; other columns differing 0 | EXACT | 1.6 |
| plane | internal_test | 973 | max abs Δp 0; max abs Δlogit 0; argmax equal 973/973; other columns differing 0 | EXACT | 1.6 |
| plane | official | 991 | max abs Δp 0; max abs Δlogit 0; argmax equal 991/991; other columns differing 0 | EXACT | 1.7 |
| plane | clean_t1 | 424 | max abs Δp 0; max abs Δlogit 0; argmax equal 424/424; other columns differing 0 | EXACT | 1.2 |
| plane | clean_t2 | 294 | max abs Δp 0; max abs Δlogit 0; argmax equal 294/294; other columns differing 0 | EXACT | 1.5 |
| segmenter | val | 784 | masks identical 784/784, min Dice 1; 28 columns: max abs Δ 0, other differing 0; min_area 0 | EXACT | 4.8 |
| segmenter | internal_test | 979 | masks identical 979/979, min Dice 1; counterfactual masks 731/731; 37 columns: max abs Δ 0, other differing 0; min_area 42 | EXACT | 10.6 |
| segmenter | official | 1000 | masks identical 1000/1000, min Dice 1; 29 columns: max abs Δ 0, other differing 0; min_area 42 | EXACT | 7.6 |
| segmenter | clean_t1 | 424 | masks identical 424/424, min Dice 1; 28 columns: max abs Δ 0, other differing 0; min_area 42 | EXACT | 4.1 |
| segmenter | clean_t2 | 294 | masks identical 294/294, min Dice 1; 28 columns: max abs Δ 0, other differing 0; min_area 42 | EXACT | 3.0 |
| gradcam | val | 784 | max abs Δ 0; layer4_low 784/784, layer3_low 784/784, layer4_low_bf16 784/784, layer3_low_bf16 784/784; max abs Δp_tumor 0 | EXACT | 21.1 |
| gradcam | internal_test | 979 | max abs Δ 0; layer4_low 979/979, layer3_low 979/979, layer4_low_bf16 979/979, layer3_low_bf16 979/979; max abs Δp_tumor 0 | EXACT | 25.5 |

No row needed the bf16 tolerance. The JSON holds equality statistics only; **L8 red-flag check not applicable (no metric against labels
computed)**. The evaluation's counterfactual and prediction-table helpers compute label-based values internally; only their equality with the
saved columns is recorded, and the summaries are discarded.

**Run ID.** The task text said P7-REP-003, which already belongs to the R3 retrain; the user chose **P7-REP-004** (2026-12-01).
**Settings per file** come from each committed run JSON: `P3-CLS-006_val` has no temperature or threshold; `P4-SEG-005_val_seg` has
min_area 0 (written before the min-area choice). Counterfactual columns and masks are recomputed where the saved file has them.
**Local choices.** CAM maps have no documented bf16 band, so anything above 1e-6 would FAIL. A changed label or decision is a FAIL even if
Δp is within tolerance. Each later `make repro-weights` / `make reproduce` run appends 13 new rows to the test-set log and overwrites
`p7_repro_weights.json`. `--val-only` writes its JSON to the scratch folder.
**Not covered.** The `plane_label_noisy` predictions stored inside the P3-PLN-002 metrics JSONs (not in the listed prediction files) were not
compared. Same machine and environment only.
**Unchanged.** `reports/predictions/` and every P0–P6 metrics file (`git diff --stat`); test-set log: 13 new rows, all `reproduction`.
`06_RUBRIC_MAP.md` has no R4 row, so it is unchanged.
**Files.** `src/btmri/report/repro_weights.py`, `tests/test_repro_weights.py`, `Makefile`, `reports/metrics/p7_repro_weights.json`,
`docs/03_EXPERIMENTS.md`, this log. **Decisions used.** D-011 (+A15), D-012, D-013 (+A17), D-016 (+A20), D-017, D-021 (+A22); L1, L5, E-P7.

## 2026-12-01 00:50 — P7.6: consolidated results, docs check, reproduce chain (R5, R6, R8 wiring) — STATUS: BLOCKED (check-docs fails)

**What was done.** `make results` (`btmri.report.consolidate`) writes `reports/metrics/p7_final_results.json` and `docs/RESULTS.md`
(sections a–k; every row = value + metrics file + JSON pointer; the approved D-015 A20 sentence is copied from the decision record).
Intuition: a table that is read from the files cannot drift from them. `tests/test_results_md.py` reads every row back and compares
it with its source. `make check-docs` (`btmri.report.check_docs`) writes `reports/metrics/p7_check_docs.json`. `make reproduce` now
runs `raw → models → repro-data → repro-retrain → repro-weights → results → check-docs`. Nothing was recomputed or re-scored; no
test-set data was read (`make raw` only hashes `data/raw`). The full chain was NOT run (P7.8).

**check-docs result: FAIL** (`reports/metrics/p7_check_docs.json` → `n_missing_by_check`). The task expected 0 missing.

| check | missing | JSON | what it is |
|---|---|---|---|
| paths | 0 | `reports/metrics/p7_check_docs.json` | every cited file exists |
| rubric_status | 0 | `reports/metrics/p7_check_docs.json` | all Done |
| run_ids | 40 | `reports/metrics/p7_check_docs.json` | audit / report / location runs of P1–P5 that never got a row in `03_EXPERIMENTS.md` |
| phase_sections | 7 | `reports/metrics/p7_check_docs.json` | `GLOSSARY.md` is one alphabetical table, with no per-phase sections |

Neither gap was patched and the checker was not loosened: adding rows to `03_EXPERIMENTS.md` was outside the task ("none expected"),
and the glossary layout is a choice for the Director. `DEFENSE.md` P7 is reported as pending P7.8. Its P0 section exists but reads
_TBD_ (the checker counts it as present). So `make reproduce` would currently stop at its last stage.

**Not available** (listed in `p7_final_results.json` → `not_available`): 5-fold CV for the five baselines; plane noisy-label
agreement count; classifier resolution-counterfactual flip count; R4 exact/total count as a field.

**Local choices.** `run_id` of the two new JSONs = `p7_final_results` / `p7_check_docs` (no new run ID, so no
`03_EXPERIMENTS.md` row). Bare file names are also looked up in `data/processed` (the rubric names `clean_test_t2.csv` bare).
RESULTS.md is in long format (one value per row) with no timestamp, so unchanged sources give an unchanged file. The baseline
ladder uses internal_test rows from `p3_baseline_vs_final.json`. A new stage `make raw` (download only if absent, then manifest
sha256). In an already-built clone the chain needs `make reproduce FORCE=1`.
**Not verified.** The Kaggle download path of `make raw`; re-running `repro-retrain` over existing P7 runs. `repro-weights` appends
test-log rows on each run, so that stage is not idempotent by design (P7.5).
**LEAKAGE CHECK (L8).** No new metric. RESULTS.md repeats values ≥ 0.99 already discussed (derived tumor / no-tumor, official
partner group (a), D-018; PHASE_3 and PHASE_4 reports).
**Tests.** `pytest -q`: 769 passed (`logs/p7_pytest_p76.log`; the three P7.6 test files re-run after the last `raw_stage.py` edit).
**Files.** `src/btmri/report/{consolidate,check_docs,raw_stage}.py`, `tests/{test_results_md,test_check_docs,test_reproduce}.py`,
`Makefile`, `docs/RESULTS.md`, the two JSONs, `06_RUBRIC_MAP.md` (Consolidated row, code `704b92e`), this log.
**Decisions used.** D-012, D-013 (+A17), D-015 (+A19, A20), D-016 (A20), D-017, D-018, D-019 (A10, A11), D-020 (A21, A23), D-021.

## 2026-12-01 01:02 — P7.6-fix1: run-ID backfill, amended docs check, R5/R6 finished — STATUS: DONE

Sub-Director decision on the P7.6 question: option B with amendments (the task's own step-3 rule is amended; no decision record changes).

**Backfill.** `scripts/backfill_experiments.py` added 40 rows to `03_EXPERIMENTS.md` from each record's run_id, timestamp, phase, task,
file path and git_hash (no metric value), each marked "backfilled in P7.6 — record existed, row was missing". A second run adds 0.
P3-REP-017/018 were already covered by the range row "P3-REP-015..018"; the check does not expand ranges, so they now have own rows too.

**Test-set check of the 40 (no STOP).** None ran a model on a test set or a `--final` evaluation.
- Read official train and test files, audit only: P1-AUD-001..011 and 013..017. P1-AUD-012 used train rows only.
- Post-processing of saved outputs: P1-AUD-018 (saved official probe audit), P3-REP-017/018 (saved predictions of the P3-CLS-006
  clean_t1 / clean_t2 `--final` runs), P4-REP-009..014 (saved outputs of the four P4-SEG-005 `--final` runs). Those `--final` runs
  have their rows in the Test-set evaluation log.
- Rebuild checks, official probe audit not re-run: P1-REP-001, P2-REP-001.
- Dev or synthetic only: P4-AUD-001, P4-ENV-001, P4-REP-001..008, P5-LOC-001, P5-LOC-002.

**check-docs (amended).** (iv) now: DEFENSE.md has a non-empty section per P0–P7 (placeholder-only counts as empty); GLOSSARY.md is
non-empty, each entry has a term and a definition, no duplicate terms. Default mode passes with pending items listed; `STRICT=1`
also requires none pending, and `make reproduce` uses it. Result (`reports/metrics/p7_check_docs.json`): 0 missing, 2 pending
(DEFENSE P0 and P7); STRICT=1 fails on those two until P7.8, as intended.

**Derived counts** (labelled "derived" in RESULTS.md and `p7_final_results.json`): classifier flip count = rate × n (refused unless
integral within 1e-9 and n is the rate's denominator); number of EXACT verdicts in `p7_repro_weights.json`. The baseline 5-fold CV
and the plane noisy-label agreement stay "not available": listed in the JSON only.

**Problem and fix.** The first placeholder pattern did not match `_TBD_` (underscores are word characters), so the real DEFENSE.md
showed 0 pending; fixed before commit. **Local choices.** An absent P0 or P7 heading is also pending; stage variables are passed by
splitting the stage string (`"check-docs STRICT=1"`). The full `make reproduce` chain was not run (P7.8).
**LEAKAGE CHECK (L8).** No new metric. **Tests.** `pytest -q`: 777 passed (`logs/p7_pytest_p76fix1.log`).
**Files.** `scripts/backfill_experiments.py`, `src/btmri/report/{check_docs,consolidate,reproduce}.py`, three test files, `Makefile`,
`docs/{03_EXPERIMENTS,06_RUBRIC_MAP,RESULTS}.md`, `p7_final_results.json`, `p7_check_docs.json`. **Decisions used.** D-017, D-018.

## 2026-12-01 01:27 — P7.7: README, constraints, HF mirror, release-notes draft, source archive, no-tumor screenshot (R7, R9 prep)

**Step 0 (quoted from the P7.6-fix1 entry above).** "**Test-set check of the 40 (no STOP).** None ran a model on a test set or a
`--final` evaluation." So no backfilled run evaluated a test set without a test-log row.

**Constraints.** `constraints.txt` = `reports/env/p7_repro_freeze.txt` without the editable line, torch and torchvision (torchaudio
is not in it). `uv pip install --dry-run -r requirements.txt -c constraints.txt --python .venv/bin/python` → "Would make no
changes". This answers the unpinned-requirements problem of P7.1.

**Hugging Face mirror (public, approved by Yahia).** https://huggingface.co/yahiaelgayarrr/brain-tumor-mri, revision
`1e6f51e8c32866130cafa03e7a5473c1258c23d9`: the 10 `models-v1` files under their release asset names, `SHA256SUMS.txt` and the
model card (`docs/release/MODEL_CARD.md`, licence CC BY 4.0). `hf` 2.4.0, already in the environment; nothing installed. Before
upload the 10 files matched `configs/models.yaml`, and a text search of them for home paths, the user name, tokens and e-mail
addresses found nothing.

**Download.** `scripts/download_models.py --source {github,hf}` (default github), `make models MODELS_SOURCE=hf`. hf = standard
library, pinned revision, same sha256 checks. `configs/models.yaml` is unchanged.

**Generated pages.** `btmri.report.public_docs` (`make public-docs`) renders `README.md`, the model card and
`docs/release/RELEASE_NOTES_v1.0.md` (draft) from `docs/templates/` and the committed JSONs. `LICENSE` = MIT. `make archive
REF=<ref>` writes `dist/brain-tumor-mri-<ref>.zip` (git-ignored); the v1.0 zip is made only after the tag.

**Screenshot (A23 Q3 swap to `brisc2025_train_02631_no_ax_t1.jpg`).** `reports/figures/p6_app_notumor.png` rebuilt from
`logs/screens/notumor_raw_{1,2,3}.png`: crop x = 985–1957; y = 395–1340, 317–1110, 395–1336; stacked in that order. Browser,
taskbar and sidebar are cut (`p6_app_tumor.png` has no sidebar). As in the P6 figures, a header row naming the sidebar settings and
grey separators were added; each stacked block was checked byte-identical to its crop. The caption in the P6 report and its
template was replaced (it also adds the D-019 FLAIR-like visual impression). This closes the "Pending" screenshot note of P6.

**Examiner path** (`reports/metrics/p7_readme_check.json`; clone of commit `a46277d` in `/tmp/btmri-readme-check`): README quick
start commands read from the file and run in order → all exit 0; `make models MODELS_SOURCE=hf` with no token; sha256 10/10;
`tests/test_app_smoke.py` 2 passed, 8 skipped (no `data/raw` in a fresh clone); `make app` headless, `/_stcore/health` → ok.
`git clone` used this machine's GitHub credentials (private repo). The health check shows the server starts; no image was
uploaded there, so model loading in that clone was not exercised.
**Cleanup NOT done:** deleting `/tmp/btmri-readme-check` was denied by the permission check; the folder is still there.

**Local choices.** Mirror location in a separate `configs/models_hf.yaml` (so `models.yaml` and `make_release.py` stay untouched).
Third screenshot crop ends after the Grad-CAM explanation line, before the expanders. README wall times come from JSONs of
separate P7 runs; `models`, `results` and `check-docs` have no recorded time and say so (refresh in P7.8). The README was checked
by an extra test that reads the headline cells back from `p7_final_results.json`.
**Not changed, now partly outdated.** `docs/APP.md` and the P6 report still say the weights need `gh auth login` (no mention of the
mirror).
**LEAKAGE CHECK (L8).** No new metric. The README, model card and release notes repeat values ≥ 0.99 already discussed (derived
tumor / no-tumor, plane; PHASE_3 and PHASE_4 reports) and carry the D-015 A20 wording.
**Test sets.** None read for scoring; no test-log row. **Tests.** `pytest -q`: 793 passed (`logs/p7_pytest_p77.log`).
**Rubric map.** No row needs the README; unchanged. **Decisions used.** D-015 (+A18–A20), D-017, D-018, D-019, D-020, D-021.

## 2026-12-01 01:41 — P7.8: cue wording, HF card refresh, APP.md, DEFENSE (P0, P7), GLOSSARY; end-to-end run to be launched

**Wording (step 1).** The A20 sentence now names the cue inside it: "Orientation cue: tumor-only measures … are not expected to
depend on it; …"; the other words are as approved. `consolidate.name_cue` derives it from the decision record, so nothing is
retyped. Changed: README, model card (the "On tumor/no-tumor values:" lead-in was dropped), RESULTS.md and
`p7_final_results.json` (note and run metadata only). The release notes never contained that sentence. The app text and the P5/P6
reports and DEFENSE P5 were not changed.
**HF mirror.** Only `README.md` (model card) uploaded; revision `14ba37fa390eba72133a891f85770eb8a0fb296c`, pinned in
`configs/models_hf.yaml`. The only file that differs from the previous revision is `README.md` (Hub tree listing). New
`scripts/check_hf_mirror.py`: download into an empty folder, sha256 10/10, card equal to the committed one
(`reports/metrics/p7_readme_check.json` → metrics.hf_recheck; `git_dirty` true, it ran before this commit).
**APP.md.** Public route `make models MODELS_SOURCE=hf` added beside the `gh` route (template and page); the limitation line about
`gh auth login` updated. P6 report unchanged.
**No-tumor caption (step 3).** Already complete in the P6 report, its template and the README; nothing added.
**DEFENSE / GLOSSARY.** P0 and P7 sections written; new P7 glossary terms. `make check-docs STRICT=1`: 0 missing, 0 pending
(`reports/metrics/p7_check_docs.json`).
**Problem found and fixed (re-run of R3).** A second `make repro-retrain` would have found the `postprocess.json` the first run left
in `models/P7-SEG-001`; the segmenter's training-time val evaluation would then have applied min_area, and its saved table would
have differed from P4-SEG-005's. `repro_retrain.forget_postprocess` removes that one file (P7 folders only) before training; unit
test added. Found by reading the code (P7.6 had listed this re-run as not verified); no training behaviour changed.
**End-to-end run (R8).** Launched after this commit with `make reproduce FORCE=1`, log `logs/p7_reproduce_final.log`. It re-runs
R4 on the test sets under E-P7 (13 more `reproduction` rows). Its outputs are not committed here (P7.9).
**LEAKAGE CHECK (L8).** No new metric. **Test sets.** None read before the launch.
**Tests.** `pytest -q`: 794 passed (`logs/p7_pytest_p78.log`).
**Decisions used.** D-015 (+A20), D-017, D-019, D-021; L1, L5, L9, E-P7.

## 2026-12-01 02:55 — P7.9: end-to-end run results (R8), README times and reproducibility block, phase-final report

**Interrupted attempt.** No edit left behind: the 15 modified files all carried times inside the run (02:16–02:40) and there was no
untracked file.
**Run (R8).** `logs/p7_reproduce_final.log`: all seven stages exit 0; per-stage and total wall time in `reports/metrics/p7_repro_final.json`
(run P7-REP-005, new `btmri.report.repro_final`, made before any other edit). Every rewritten JSON is equal to the version at the
starting commit apart from run bookkeeping; `docs/RESULTS.md` byte-identical; the test-set log gained a second set of `reproduction`
rows and nothing else.
**Named exceptions** (outside time stamps, git state, code hash, environment, wall times): see the record. Two are not time or git
fields: the line counts of `03_EXPERIMENTS.md` stored in `p7_repro_data.json`, and its empty `semantic_diff`, which is written only
when `ORIGINAL=` is passed. Neither is a result value.
**Docs.** README template: stage times of this one run, "Reproducibility" section, one exploratory post-hoc key finding; release-notes
draft times; HF card not re-uploaded. DEFENSE P5 and app text: "the orientation cue" (AppTest smoke test passed). DEFENSE P7 question
on private code: supplied answer inserted verbatim in place of the earlier one. `PHASE_7_REPORT.md` from its template
(`btmri.report.p7_report`).
**Original clone.** Clean, fast-forwarded from `c27de8b` to `eeb264f`, test suite run with its own `.venv`
(`reports/metrics/p7_pytest_clones.json`).
**Scratch folders.** The `data/processed_prev_*` folders (including the one this run's `FORCE=1` made) and `/tmp/btmri-readme-check`
were no longer present when P7.9 started checking; this session did not delete them.
**Problem.** One compound shell command at the start of the session was denied by the permission check and not retried as written.
**LEAKAGE CHECK (L8).** No new metric. The retrain's val derived binary accuracies and the official partner-group accuracy quoted in
the README are ≥ 0.99; see `PHASE_7_REPORT.md` §6 (including the class-mix difference between the two partner groups).
**Test sets.** None read by this task; the end-to-end run's E-P7 pass is the one logged. `p7_check_docs.json` was rewritten by this
task's `make check-docs`, so it now differs from the run's copy in its counts.
**Local choices.** As listed in `PHASE_7_REPORT.md` §5. `06_RUBRIC_MAP.md` has no row for R8, so it is unchanged.
**Files.** `src/btmri/report/{repro_final,p7_report}.py`, `tests/{test_repro_final,test_p7_report}.py`, three templates,
`README.md`, `docs/release/RELEASE_NOTES_v1.0.md`, `docs/DEFENSE.md`, `app/streamlit_app.py`, `docs/03_EXPERIMENTS.md`, this log,
the run's rewritten records. **Decisions used.** D-017, D-018, D-021; L1, L5, L8, L9, E-P7.

## 2026-12-01 03:15 — P7.9-fix1: class-mix caveat on the exploratory copy-location finding

**Correction of P7.9.** `PHASE_7_REPORT.md` §6 (and the P7.9 summary) said that, because of the class mix, the gap is not
memorization alone. The data does not support that: meningioma, not glioma, has the lowest classifier recall on val, internal
test, official and both clean sets, and it is concentrated in the group with a copy. The mix only means the two groups are not
like for like. The requested first wording ("glioma is the hardest class") was stopped on the same evidence; the Sub-Director
chose option A.
**Done.** One sentence, built from `reports/metrics/p3_eval_official.json` by `consolidate.class_mix_caveat`, in the README and
`docs/RESULTS.md` after the result, and in the report §6. The release notes do not show this result, so they are unchanged.
DEFENSE P3 and the P3 report are unchanged. No new metric. **Test sets.** None read (saved metrics JSON only).
**Files.** `src/btmri/report/{consolidate,public_docs}.py`, `tests/test_copy_caveat.py`, two templates, `README.md`,
`docs/RESULTS.md`, `p7_final_results.json`, `p7_check_docs.json`, `docs/phases/PHASE_7_REPORT.md`, this log.
**Decisions used.** D-018.

P7 accepted by Director 2026-12-01 ~03:30 (written ACCEPT received)

## 2026-12-01 03:36 — P7.close-2 (A25): docs-only patch v1.0.1

**Done.** Release-notes template and page: draft wording removed, "v1.0.1 (docs-only)" section added. Phase 7 report: status line
changed to accepted; three statements that contradicted it (header tag sentence, §1 on R9, the R9 row) updated, and the one test
assertion on the status line with them. `03_EXPERIMENTS.md`: A25 note under the test-set log; no row edited.
Tag `v1.0` is not moved. No file under `src/`, `configs/` or `app/` changed; no new metric. **Test sets.** None read.
**Decisions used.** D-017, D-021 (A25).
