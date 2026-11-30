PY := .venv/bin/python

.PHONY: public-docs archive raw repro-data ct-scores repro-retrain repro-weights results check-docs models train-baselines resolution-reference probes-p2-dry outliers-after smoke aug-figure zero-background probes-p2 probes-p2-test train-cls train-plane train-seg eval xai app reproduce splits exclusion-effect groups ct-closure ct-screen-r3 ct-screen ct-candidates preprocess exclusions data-offline probe-errors repro-check p1-reproduce probes probes-test probes-docs env-check test data metadata p2-reproduce p2-snapshot p2-compare
# P2.3b: CT-look-alike evidence gallery (reads groups + tier-2 features; excludes nothing)
ct-screen: groups
	$(PY) -m btmri.preprocessing.split_groups_all --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.ct_screen --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups_docs

ct-closure: ct-screen-r3
	$(PY) -m btmri.preprocessing.ct_closure --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups_docs

ct-screen-r3:  # needs `make ct-screen` run once before (ct_screen refuses to overwrite P2-AUD-003); P2.3d: round-2 verdicts in, round-3 gallery (overwrites the P2-AUD-002 JSON, keeps it as history)
	$(PY) -m btmri.preprocessing.ct_screen_r3 --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups_docs

ct-candidates: groups  # P2.3b only; superseded by ct-screen (refuses to overwrite the P2-AUD-002 JSON)
	$(PY) -m btmri.preprocessing.ct_candidates --config configs/splits.yaml

env-check:
	$(PY) -m btmri.utils.env_check $(ENV_CHECK_ARGS)

test:
	$(PY) -m pytest -q

# P1.1: download (skipped if zip is consistent), manifest, summary, cls<->seg mapping, then read-only raw data.
# Summary exits 2 if the paper-count gate trips; make stops there.
data:
	$(PY) -m btmri.data.download --config configs/audit.yaml
	$(PY) -m btmri.data.index --config configs/audit.yaml
	$(PY) -m btmri.audit.p1_dataset_summary --config configs/audit.yaml
	$(PY) -m btmri.audit.p1_cls_seg_mapping --config configs/audit.yaml
	$(PY) -m btmri.audit.p1_counts_figure --config configs/audit.yaml
	chmod -R a-w data/raw/brisc2025

# P1.2: one row per classification image -> data/processed/metadata.parquet
metadata:
	$(PY) -m btmri.data.metadata --config configs/audit.yaml

# P1 audit steps so far: metadata, summary stats, type checks, sample figures, duplicate audit (exact + NCC), cluster assignment (after metadata), figures, causes, threshold decision
audit: metadata
	$(PY) -m btmri.audit.describe --config configs/audit.yaml
	$(PY) -m btmri.audit.type_checks --config configs/audit.yaml
	$(PY) -m btmri.audit.sample_figures --config configs/audit.yaml
	$(PY) -m btmri.audit.duplicates --config configs/audit.yaml
	$(PY) -m btmri.audit.assign_clusters --config configs/audit.yaml
	$(PY) -m btmri.audit.label_conflicts --config configs/audit.yaml
	$(PY) -m btmri.audit.dup_figures --config configs/audit.yaml
	$(PY) -m btmri.audit.dup_causes --config configs/audit.yaml
	$(PY) -m btmri.audit.threshold_decision --config configs/audit.yaml
	$(PY) -m btmri.audit.dup_random_grid --config configs/audit.yaml
	$(PY) -m btmri.audit.missing --config configs/audit.yaml
	$(PY) -m btmri.audit.imputation_demo --config configs/audit.yaml
	$(PY) -m btmri.audit.outliers --config configs/audit.yaml
	$(PY) -m btmri.audit.outliers --config configs/audit.yaml --add-followups-only
	$(PY) -m btmri.audit.balance --config configs/audit.yaml
	$(PY) -m btmri.audit.visualize --config configs/audit.yaml
	$(PY) -m btmri.audit.gallery_verdicts

# P1.6 shortcut probes. The official-test audit (E2) is a separate, flagged target: it refuses to overwrite an existing
# audit file (CLAUDE.md L5); on a fresh clone the file does not exist, so `make probes-test` just runs.
probes:
	$(PY) -m btmri.audit.probes --config configs/audit.yaml --stage cv
	$(PY) -m btmri.audit.probe_smote --config configs/audit.yaml

probes-test:
	$(PY) -m btmri.audit.probes --config configs/audit.yaml --stage test --official-test-audit
	$(PY) -m btmri.audit.probe_figures --config configs/audit.yaml

# P2.1: exclusions.csv, plane_label_noisy, exact-duplicate drop flags, missing-value actions (`preprocess` will depend on it)
exclusions:
	$(PY) -m btmri.preprocessing.exclusions --config configs/preprocess.yaml

# P2.2: D-004 standardization (depends on exclusions)
preprocess: exclusions
	$(PY) -m btmri.preprocessing.standardize --config configs/preprocess.yaml

# P2.3/P2.3b: cropped tier-1 NCC, tier-2 CNN features, split-grouping + tier-2 sweeps, FINAL split groups (NCC 0.93 + tier-2 cosine 0.87; depends on preprocess)
groups: preprocess
	$(PY) -m btmri.preprocessing.ncc_crop --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.tier2 --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups_all --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups_after_exclusions --config configs/splits.yaml

# P3: training and evaluation. Examples: `make train-cls FOLD=1`, `make eval RUN=P3-CLS-001 SPLIT=val EVAL_ARGS=--counterfactual`.
# Test splits need EVAL_ARGS=--final and are scored once per model (CLAUDE.md L5).
FOLD ?= 0
SPLIT ?= val
CLS_CONFIG ?= configs/cls_base.yaml
PLANE_CONFIG ?= configs/plane.yaml
SEG_CONFIG ?= configs/seg_base.yaml
BASELINE_CONFIG ?= configs/baselines.yaml

# Non-torch rungs of the baseline ladder; the small CNN is `make train-cls CLS_CONFIG=configs/cls_small_cnn.yaml`.
train-baselines:
	$(PY) -m btmri.train.baselines --config $(BASELINE_CONFIG) --fold $(FOLD)

train-cls:
	$(PY) -m btmri.train.classify --config $(CLS_CONFIG) --fold $(FOLD) $(TRAIN_ARGS)

train-plane:
	$(PY) -m btmri.train.classify --config $(PLANE_CONFIG) --fold $(FOLD) $(TRAIN_ARGS)

eval:
	@test -n "$(RUN)" || { echo "usage: make eval RUN=<run_id> [SPLIT=val] [EVAL_ARGS=...]"; exit 2; }
	$(PY) -m btmri.eval --run-id $(RUN) --split $(SPLIT) $(EVAL_ARGS)

# P4: U-Net. Smoke: `make train-seg SEG_CONFIG=configs/seg_smoke.yaml TRAIN_ARGS="--run-id P4-SEG-001"`.
# Evaluation: `make eval RUN=<run_id> SPLIT=val EVAL_ARGS="--task seg"` (test splits also need --final).
train-seg:
	$(PY) -m btmri.train.segment --config $(SEG_CONFIG) --fold $(FOLD) $(TRAIN_ARGS)

# P5.4: Grad-CAM pre-flight on fold-0 val only. The test run is typed by hand: python -m btmri.xai.run --split internal_test --final
xai:
	$(PY) -m btmri.xai.run --config configs/xai.yaml --split val

# P6.3: local demo at http://localhost:8501 (server settings: .streamlit/config.toml).
app:
	.venv/bin/streamlit run app/streamlit_app.py

# P6.4 (D-021): fetch the released weights and verify their sha256. MODELS_SOURCE=hf uses the public Hugging Face mirror (no
# login); the default, github, reads the private release (`gh auth login` first).
MODELS_DIR ?= models
MODELS_SOURCE ?= github
models:
	$(PY) scripts/download_models.py --dest $(MODELS_DIR) --source $(MODELS_SOURCE)

# P7.7: README.md, the model card and the release-notes draft, generated from the committed metrics JSONs.
public-docs:
	$(PY) -m btmri.report.public_docs

# P7.7: source archive of one commit or tag (tracked files only, so no data and no weights). `make archive REF=v1.0`.
DIST ?= dist
archive:
	@test -n "$(REF)" || { echo "usage: make archive REF=<tag or commit>"; exit 2; }
	@mkdir -p $(DIST)
	git archive --format=zip --prefix=brain-tumor-mri-$(REF)/ -o $(DIST)/brain-tumor-mri-$(REF).zip $(REF)

# P7 (R8): fresh-clone reproduction. Stages run in this order, one at a time (.NOTPARALLEL: never two GPU stages at once), stop at
# the first failure and are logged to logs/reproduce_<timestamp>.log with the wall time per stage. Nothing here may point at another
# clone. In a clone whose data/processed is already built use `make reproduce FORCE=1` (repro-data moves the folder aside).
.NOTPARALLEL:
REPRO_STAGES := raw models repro-data repro-retrain repro-weights results "check-docs STRICT=1"

reproduce:
	@$(PY) -m btmri.report.reproduce $(REPRO_STAGES)

# P7.2: recompute the CT-screen scores from raw (committed functions, no verdicts); needs metadata.parquet + label_conflicts.csv.
ct-scores:
	$(PY) -m btmri.preprocessing.ct_scores_only --config configs/splits.yaml

# R2: p1-reproduce -> ct-scores -> p2-reproduce into data/processed, then compare with reports/metrics/p7_processed_reference.json.
# Refuses a non-empty data/processed; FORCE=1 moves it to data/processed_prev_<ts>/. ORIGINAL=<dir> adds a semantic diff of differences.
repro-data:
	$(PY) -m btmri.report.repro_data run $(if $(filter 1,$(FORCE)),--force) $(if $(ORIGINAL),--original $(ORIGINAL))

# R3: retrain cls -> plane -> seg from the released recipes (one GPU job at a time), then T / A15 / min-area / guard t on fold-0 val
# and the tolerance table. Needs the released configs (`make models`). SMOKE=1: tiny epochs, everything under logs/p7_smoke/.
repro-retrain:
	$(PY) -m btmri.report.repro_retrain run $(if $(filter 1,$(SMOKE)),--smoke)
	$(if $(filter 1,$(SMOKE)),,$(PY) -m btmri.report.repro_retrain review)

# R4 (Brief exception E-P7): sha256 check of models/ (fails if missing or different), then the released checkpoints recompute the
# saved predictions: fold-0 val first (gate), then the test sets. Equality only; each run appends 13 rows to the test-set log.
repro-weights:
	$(PY) scripts/download_models.py --dest models --verify-only
	$(PY) -m btmri.report.repro_weights

# R5: p7_final_results.json + docs/RESULTS.md, read from the committed metrics JSONs (nothing recomputed).
results:
	$(PY) -m btmri.report.consolidate

# R6: cited paths, rubric statuses, run IDs, DEFENSE sections and glossary; exit 1 on any missing item. STRICT=1: pending items fail too.
check-docs:
	$(PY) -m btmri.report.check_docs $(if $(filter 1,$(STRICT)),--strict)

# First reproduction stage: download only if data/raw is absent, then sha256 vs the committed P1 manifest hash.
raw:
	$(PY) -m btmri.report.raw_stage

# P1.6 docs tables are generated from the probe JSON (no hand-typed numbers)
probes-docs:
	$(PY) -m btmri.audit.probe_docs --config configs/audit.yaml

# P1.7: the same steps as `data` but without the Kaggle download (offline rebuild from data/raw).
data-offline:
	$(PY) -m btmri.data.index --config configs/audit.yaml
	$(PY) -m btmri.audit.p1_dataset_summary --config configs/audit.yaml
	$(PY) -m btmri.audit.p1_cls_seg_mapping --config configs/audit.yaml
	$(PY) -m btmri.audit.p1_counts_figure --config configs/audit.yaml

# read-only analysis of the saved E2 audit + metadata (no model fit, no test scoring)
probe-errors:
	$(PY) -m btmri.audit.probe_error_analysis --config configs/audit.yaml

# compare every p1_*.json `metrics` section with git HEAD
repro-check:
	$(PY) -m btmri.audit.repro_check --config configs/audit.yaml

# P1 rebuild from data/raw. Deliberately does NOT include `probes-test` (official-test audit, CLAUDE.md L5).
p1-reproduce: data-offline audit probes probe-errors probes-docs repro-check

exclusion-effect:
	$(PY) -m btmri.preprocessing.exclusion_effect --config configs/preprocess.yaml

# P2.4: internal-test hold-out, dev folds, official clean-t1/t2 lists, roles, leakage-test inputs; then figure + 04_DATA_AUDIT section 10 from the JSON.
# Test sets are only listed here (L1); `make splits` twice gives byte-identical CSVs (pytest: test_rebuild_in_a_temp_dir_gives_identical_csv_hashes).
splits: groups
	$(PY) -m btmri.data.splits --config configs/splits.yaml
	$(PY) -m btmri.data.splits_report

# P2.5 / P2.5c shortcut probes on processed images (A9, A12). `probes-p2` never touches the official test (dev CV only, incl. the A12
# criterion (ii*) and the residual-shortcut record); `probes-p2-test` is the one-shot official audit.
probes-p2:
	$(PY) -m btmri.audit.probes_p2 --stage features
	$(PY) -m btmri.audit.probes_p2 --stage cv
	$(PY) -m btmri.audit.probes_p2 --stage features_z
	$(PY) -m btmri.audit.probes_p2 --stage cv_z
	$(PY) -m btmri.audit.probes_p2 --stage diag_blur
	$(PY) -m btmri.audit.probes_p2 --stage cv_a12
	$(PY) -m btmri.audit.probes_p2 --stage traces
	$(PY) -m btmri.audit.probes_p2 --stage compare
	$(PY) -m btmri.audit.probes_p2_docs

# P2.5c (A12 item 5): d = 10 px is FIXED in configs/preprocess.yaml (no automatic choice from masks). `apply` writes crops_z/ + metadata columns +
# review figure; `safety` re-checks, per role (dev / internal_test / official_test / excluded), that 0 tumor pixels are zeroed (run P2-PRE-006).
zero-background:
	$(PY) -m btmri.preprocessing.zero_background --stage apply
	$(PY) -m btmri.preprocessing.zero_background --stage safety

# One scoring per configuration (CLAUDE.md L5): refuses to run if the audit JSON or the predictions already exist. The Python stage ALSO refuses
# (and without a passing A12 criterion). `probes-p2-dry` runs the identical code on dev fold 0 (no official image).
probes-p2-dry:
	$(PY) -m btmri.audit.probes_p2 --stage test_dry

probes-p2-test:
	@if [ -e reports/metrics/p2_probe_test_audit.json ] || [ -e reports/metrics/p2_probe_predictions_official.parquet ]; then \
		echo "REFUSED: the official probe audit already exists; each configuration is scored once (L5). Re-scoring needs the Director."; exit 1; fi
	$(PY) -m btmri.audit.probes_p2 --stage test --official-test-audit
	$(PY) -m btmri.audit.probes_p2 --stage traces
	$(PY) -m btmri.audit.probes_p2 --stage compare
	$(PY) -m btmri.audit.probes_p2_docs

# P2.6: outliers after preprocessing (dev only, run P2-AUD-005), augmentation sanity figure, GPU one-batch smoke tests (run P2-SPL-007)
outliers-after:
	$(PY) -m btmri.audit.outliers_p2

aug-figure:
	$(PY) -m btmri.data.aug_figure

smoke:
	$(PY) -m btmri.data.smoke

# P2.6b (A12): resolution metadata + dev-only reference (run P2-PRE-007), counterfactual figure; smoke/aug-figure above use the new train transform
resolution-reference:
	$(PY) -m btmri.data.resolution_reference
	$(PY) -m btmri.audit.counterfactual_validity
	$(PY) -m btmri.data.resolution_figure
	$(PY) -m btmri.data.resolution_docs

# P2.7: the whole Phase 2 chain rebuilt from data/raw (after `make data-offline audit`, i.e. metadata.parquet exists). Run it from a clean committed tree.
# Deliberately NOT included: (1) the official probe audit `probes-p2-test` (one scoring per configuration, CLAUDE.md L5); (2) the interactive CT-screen
# rounds 1-3 (`ct-screen`, `ct-screen-r3`: each round's candidate list depended on the previous round's visual verdicts and on the exclusion list of
# that moment, so they are a dated record, not a rebuildable step). What is rebuilt from `configs/ct_review.yaml` (the committed verdicts): the exclusion
# list (73 rows) and the closure table (`ct_closure`); `ct_scores.parquet` is read as the retained evidence of the screen; (3) figure-only steps (aug-figure).
# P7.2: `safety` runs after `splits` (it reports per metadata `role`, which `splits` creates), so the chain also works from an empty
# data/processed; it only reads images and writes p2_zeroing.json. `ct_scores.parquet` must exist first (`make ct-scores`).
p2-snapshot:
	$(PY) -m btmri.audit.p2_repro_check --stage snapshot

p2-compare:
	$(PY) -m btmri.audit.p2_repro_check --stage compare

p2-reproduce: p2-snapshot
	$(PY) -m btmri.preprocessing.exclusions --config configs/preprocess.yaml
	$(PY) -m btmri.preprocessing.standardize --config configs/preprocess.yaml
	$(PY) -m btmri.preprocessing.zero_background --stage apply
	$(PY) -m btmri.preprocessing.ncc_crop --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.tier2 --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.split_groups_all --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.ct_closure --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.exclusions --config configs/preprocess.yaml
	$(PY) -m btmri.preprocessing.split_groups_after_exclusions --config configs/splits.yaml
	$(PY) -m btmri.preprocessing.exclusion_effect --config configs/preprocess.yaml
	$(PY) -m btmri.preprocessing.split_groups_docs
	$(PY) -m btmri.data.splits --config configs/splits.yaml
	$(PY) -m btmri.data.splits_report
	$(PY) -m btmri.preprocessing.zero_background --stage safety
	$(MAKE) probes-p2
	$(MAKE) outliers-after
	$(MAKE) smoke
	$(MAKE) resolution-reference
	$(MAKE) p2-compare
