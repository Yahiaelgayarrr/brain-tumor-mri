PY := .venv/bin/python

.PHONY: env-check test data metadata preprocess splits train-cls train-plane train-seg eval xai app reproduce

env-check:
	$(PY) -m btmri.utils.env_check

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

preprocess splits train-cls train-plane train-seg eval xai app reproduce:
	@echo "not yet implemented — phase N ($@)"
