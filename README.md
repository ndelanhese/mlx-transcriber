# MLX Transcriber

Local audio transcription for macOS and Linux. Convert one file, multiple files, or entire folders into complete transcripts.

macOS on Apple Silicon uses MLX Whisper. Linux, including Arch Linux, uses faster-whisper. Presets, the CLI, the desktop window, and the txt, SRT, and JSON files are the same on both systems.

## Features

- Desktop UI with file picker, multi-file selection, and folder selection
- CLI for repeatable batch transcription
- Outputs `.txt`, `.srt`, and `.json` for every audio file
- Balanced, low-memory, and quality model presets
- Models downloaded from Hugging Face on first run

## Requirements

- Python 3.10 or newer
- FFmpeg
- macOS on Apple Silicon, or Linux

### macOS

```bash
brew install ffmpeg
```

### Arch Linux

```bash
sudo pacman -S --needed python python-pip ffmpeg tk
```

`ffmpeg` is required for audio. `tk` is required for the desktop window. The CLI works without `tk`.

CPU transcription works with the pip package. An NVIDIA GPU is used when CUDA is available. Install the NVIDIA driver so `nvidia-smi` works, then use `--device auto` or `--device cuda`. GPU setups also need CUDA 12 and cuDNN 8, as required by CTranslate2.

### Other Linux

Install Python 3.10+, ffmpeg, and the Python Tk bindings from your distribution. Debian and Ubuntu can use `sudo apt install python3-venv ffmpeg python3-tk`.

## Install

```bash
git clone https://github.com/ndelanhese/mlx-transcriber.git
cd mlx-transcriber
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Check the local setup:

```bash
mlx-transcriber --check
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
python -m mlx_transcriber.desktop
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

These commands are the same on macOS and Linux. On Linux, add `--device cpu` or `--device cuda` when you want to choose the device yourself. `auto` uses an NVIDIA GPU when CUDA is available.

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

| Preset | macOS model | Linux model |
| --- | --- | --- |
| balanced | `mlx-community/whisper-large-v3-turbo` | `large-v3-turbo` |
| low-memory | `mlx-community/whisper-large-v3-turbo-q4` | `large-v3-turbo` in int8 |
| quality | `mlx-community/whisper-large-v3` | `large-v3` |

Known preset ids are translated, so an MLX repo from a macOS command still selects the matching Linux model. Any other id is passed to the active backend.

Custom model on macOS:

```bash
mlx-transcriber ~/Audio --model mlx-community/whisper-large-v3-turbo-q4
```

Custom model on Linux:

```bash
mlx-transcriber ~/Audio --model large-v3-turbo --device cpu
```

## Output

For each audio file, the transcriber creates:

- `filename.txt`: full transcript
- `filename.srt`: subtitle timestamps
- `filename.json`: full Whisper result with segments

## Notes

First run downloads the selected model.

On a Mac M1 Pro with 16 GB RAM, start with `Balanced - large-v3-turbo`. Use `Low memory - large-v3-turbo-q4` if memory pressure is high. On Linux, the low-memory preset is the same size in int8.

Whisper can hallucinate during silence or noisy audio. Review transcripts before using them in legal, medical, financial, or other high-stakes contexts.
