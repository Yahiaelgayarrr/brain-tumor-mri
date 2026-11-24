PY := .venv/bin/python

.PHONY: env-check test data audit preprocess splits train-cls train-plane train-seg eval xai app reproduce

env-check:
	$(PY) -m btmri.utils.env_check

test:
	$(PY) -m pytest -q

data audit preprocess splits train-cls train-plane train-seg eval xai app reproduce:
	@echo "not yet implemented — phase N ($@)"
