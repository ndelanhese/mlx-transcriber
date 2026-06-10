# Contributing

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Guidelines

- Keep the UI simple and local-first.
- Do not upload audio to external services.
- Add tests for pure logic before changing transcript output formats.
- Keep user-facing text in English.

