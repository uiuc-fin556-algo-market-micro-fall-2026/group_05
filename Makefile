PYTHON ?= python3

.PHONY: setup test lint format doctor
setup:
	$(PYTHON) -m pip install -e ".[dev]"
test:
	$(PYTHON) -m pytest
lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .
doctor:
	$(PYTHON) -m marketmaker.cli --config configs/default.toml doctor
