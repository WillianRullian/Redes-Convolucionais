PYTHON ?= python

.PHONY: install install-dev lint format test train-smoke jupyter-local vm-up vm-down

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[all]"

lint:
	$(PYTHON) -m ruff check src tests scripts

format:
	$(PYTHON) -m ruff format src tests scripts

test:
	$(PYTHON) -m pytest -v

train-smoke:
	$(PYTHON) -m cufs_cnn train --synthetic --epochs 2 --batch-size 8 --output-dir .tmp_smoke

jupyter-local:
	$(PYTHON) -m cufs_cnn notebook --host 127.0.0.1 --port 8888

vm-up:
	docker compose up --build -d

vm-down:
	docker compose down
