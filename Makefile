PY := .venv/bin/python -I -W ignore
CLI := $(PY) -m musclegen

.PHONY: env test test-slow lint
env:
	uv sync

test:
	$(PY) -m pytest -q

test-slow:
	$(PY) -m pytest -q -m slow

lint:
	.venv/bin/ruff format --check src tests && .venv/bin/ruff check src tests
