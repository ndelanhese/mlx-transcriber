# Contributing

## Local Setup

macOS:

```bash
brew install ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Arch Linux:

```bash
sudo pacman -S --needed python python-pip ffmpeg tk
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
mlx-transcriber --check
```

## Layout

- `core.py` finds audio files and writes txt, SRT, and JSON.
- `config.py` selects the backend, presets, languages, and install hints.
- `languages.py` maps Whisper language names and codes.
- `engines.py` runs MLX Whisper or faster-whisper. Those libraries are imported only when a job starts.
- `cli.py` and `ui.py` are the two front ends. `desktop.py` turns a missing Tk install into a short message.

## Guidelines

- Keep the UI simple and local-first.
- Do not upload audio to external services.
- Keep macOS on MLX Whisper and Linux on faster-whisper. Share file handling and output writing.
- Add tests for pure logic before changing transcript output formats.
- Tests must pass without Apple Silicon, a GPU, or a model download.
- Keep user-facing text in English.
