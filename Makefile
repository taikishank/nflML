PYTHON := ./bin/python

.PHONY: help data features train test lint

help:
	@echo "Targets:"
	@echo "  data      Build PBP + coordinator cache (data/cache/pbp_with_coordinators.parquet)"
	@echo "  features  Build labeled play cache (data/cache/labeled_plays.parquet)"
	@echo "  train     Train final balanced model, tune thresholds, save to models/predictor/"
	@echo "  test      Run the full test suite (expects all caches present)"
	@echo "  lint      Type-check with mypy"

data:
	$(PYTHON) -m src.data.fetch

features: data
	$(PYTHON) -m src.features.labels

train: features
	$(PYTHON) scripts/train_and_save.py

test:
	$(PYTHON) -m pytest tests/ -q

lint:
	$(PYTHON) -m mypy src/ --ignore-missing-imports
