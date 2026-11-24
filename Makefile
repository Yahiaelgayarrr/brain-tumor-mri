PY := .venv/bin/python

.PHONY: env-check test data audit preprocess splits train-cls train-plane train-seg eval xai app reproduce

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

audit preprocess splits train-cls train-plane train-seg eval xai app reproduce:
	@echo "not yet implemented — phase N ($@)"
