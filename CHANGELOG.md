# Changelog

## 0.2.0

- Added Linux support, including Arch Linux, through faster-whisper.
- Kept MLX Whisper as the macOS backend, with the same presets and txt, SRT, and JSON output.
- Preset names are shared. Known model ids are translated between MLX and faster-whisper.
- Added `mlx-transcriber --check` for platform, ffmpeg, engine, and desktop UI status.

## 0.1.0

- Initial desktop UI and CLI release.
- Added text, SRT, and JSON transcript output.
- Added balanced, low-memory, and quality model presets.
