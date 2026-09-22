.PHONY: setup ui transcribe check test

setup:
	python3 -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip
	. .venv/bin/activate && pip install -e ".[dev]"

ui:
	. .venv/bin/activate && python -m mlx_transcriber.ui

transcribe:
	. .venv/bin/activate && python -m mlx_transcriber.cli

check:
	python3 -m compileall -q src/mlx_transcriber tests

test:
	. .venv/bin/activate && pytest -q
