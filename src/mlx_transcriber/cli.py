from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import (
    DEFAULT_MODEL,
    LOW_MEMORY_MODEL,
    QUALITY_MODEL,
    TranscriptionJob,
    find_audio_files,
    transcribe,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local batch audio transcription for Apple Silicon using MLX Whisper."
    )
    parser.add_argument("input", nargs="+", type=Path, help="Audio files or folders.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("transcripts"),
        help="Folder for generated transcripts.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="MLX Whisper model or local model path.",
    )
    parser.add_argument(
        "--preset",
        choices=("balanced", "low-memory", "quality"),
        default="balanced",
        help="Model preset. Ignored when --model is set explicitly.",
    )
    parser.add_argument(
        "--language",
        default="Portuguese",
        help='Spoken language. Use "English", "Spanish", etc. Use "auto" for detection.',
    )
    parser.add_argument(
        "--task",
        choices=("transcribe", "translate"),
        default="transcribe",
        help="Transcribe original language or translate to English.",
    )
    parser.add_argument("--recursive", action="store_true", help="Search folders recursively.")
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Add word-level timestamps to JSON output.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print model progress if supported.")
    return parser


def resolve_model(args: argparse.Namespace) -> str:
    if args.model != DEFAULT_MODEL:
        return args.model
    return {
        "balanced": DEFAULT_MODEL,
        "low-memory": LOW_MEMORY_MODEL,
        "quality": QUALITY_MODEL,
    }[args.preset]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    language = None if args.language.lower() == "auto" else args.language
    model = resolve_model(args)

    files = find_audio_files(args.input, recursive=args.recursive)
    if not files:
        print("No supported audio files found.", file=sys.stderr)
        return 1

    print(f"Found {len(files)} audio file(s).")
    for file_path in files:
        job = TranscriptionJob(
            audio_path=file_path,
            output_dir=args.output_dir,
            model=model,
            language=language,
            task=args.task,
            word_timestamps=args.word_timestamps,
            verbose=args.verbose,
        )
        output = transcribe(job, progress=print)
        print(f"Text: {output.text_path}")

    print(f"Finished. Output folder: {args.output_dir.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

