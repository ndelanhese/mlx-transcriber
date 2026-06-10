# MLX Transcriber

Local audio transcription for Apple Silicon. Convert one file, multiple files, or entire folders into complete transcripts using MLX Whisper.

## Features

- Desktop UI with file picker, multi-file selection, and folder selection
- CLI for repeatable batch transcription
- Outputs `.txt`, `.srt`, and `.json` for every audio file
- Balanced, low-memory, and quality model presets
- Works locally on Mac, with models downloaded from Hugging Face on first run

## Requirements

- macOS on Apple Silicon
- Python 3.10 or newer
- FFmpeg

Install FFmpeg:

```bash
brew install ffmpeg
```

## Install

```bash
git clone https://github.com/ndelanhese/mlx-transcriber.git
cd mlx-transcriber
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
pytest -q
```

## Run Desktop UI

```bash
source .venv/bin/activate
mlx-transcriber-ui
```

You can also run:

```bash
python -m mlx_transcriber.ui
```

## Run CLI

Single file:

```bash
mlx-transcriber ~/Audio/interview.mp3 --output-dir transcripts
```

Multiple files:

```bash
mlx-transcriber ~/Audio/part-1.mp3 ~/Audio/part-2.mp3 --output-dir transcripts
```

Folder:

```bash
mlx-transcriber ~/Audio --recursive --output-dir transcripts
```

## Model Presets

Balanced default:

```bash
mlx-transcriber ~/Audio --preset balanced
```

Lower memory:

```bash
mlx-transcriber ~/Audio --preset low-memory
```

Higher quality:

```bash
mlx-transcriber ~/Audio --preset quality
```

Custom MLX model:

```bash
mlx-transcriber ~/Audio --model mlx-community/whisper-large-v3-turbo-q4
```

## Output

For each audio file, MLX Transcriber creates:

- `filename.txt`: full transcript
- `filename.srt`: subtitle timestamps
- `filename.json`: full Whisper result with segments

## Notes

First run downloads the selected model. For a Mac M1 Pro with 16 GB RAM, start with `Balanced - large-v3-turbo`. Use `Low memory - large-v3-turbo-q4` if memory pressure is high.

Whisper can hallucinate during silence or noisy audio. Review transcripts before using them in legal, medical, financial, or other high-stakes contexts.
