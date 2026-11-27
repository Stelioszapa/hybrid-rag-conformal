PY ?= python
CFG ?= configs/synthetic.yaml

.PHONY: install install-models test lint smoke reproduce ablate clean

install:
	$(PY) -m pip install -e ".[dev]"

install-models:
	$(PY) -m pip install -e ".[dev,models]"

test:
	$(PY) -m pytest

lint:
	ruff check src tests

smoke:            ## offline end-to-end run with stub models (about 1 min, CPU)
	$(PY) -m src.cli all -c configs/synthetic.yaml

reproduce:        ## main experiment: SciFact + 50k distractors, real models (GPU recommended)
	$(PY) -m src.cli all -c configs/scifact_50k.yaml

ablate:           ## validation-only chunk-size / fusion tuning (256 vs 512)
	$(PY) -m src.cli tune -c configs/scifact_50k.yaml

clean:
	rm -rf results/synthetic .pytest_cache
