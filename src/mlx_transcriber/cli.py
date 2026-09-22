from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import (
    FASTER_WHISPER_BACKEND,
    PRESET_NAMES,
    app_description,
    current_backend,
    format_runtime_report,
    normalize_language,
    resolve_device,
    resolve_model,
    runtime_checks,
    runtime_ready,
)
from .core import TranscriptionJob, find_audio_files, transcribe
from .engines import get_engine
from .errors import TranscriberError


def build_parser() -> argparse.ArgumentParser:
    try:
        description = app_description(current_backend())
    except TranscriberError as exc:
        description = str(exc)
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "input",
        nargs="*",
        type=Path,
        help="Audio files or folders.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("transcripts"),
        help="Folder for generated transcripts.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model id or local path. On macOS, use an MLX repo. "
            "On Linux, use a faster-whisper size or CTranslate2 repo. "
            "Omit this to use --preset. Known preset ids are translated between backends."
        ),
    )
    parser.add_argument(
        "--preset",
        choices=PRESET_NAMES,
        default="balanced",
        help="Model preset. Ignored when --model is set.",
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
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Linux backend device. auto uses an NVIDIA GPU when CUDA is available.",
    )
    parser.add_argument("--recursive", action="store_true", help="Search folders recursively.")
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Add word-level timestamps to JSON output.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print model progress if supported.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Show platform, backend, and dependency status, then exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check:
        checks = runtime_checks()
        print(format_runtime_report(checks))
        return 0 if runtime_ready(checks) else 1
    if not args.input:
        parser.error("the following arguments are required: input")

    try:
        return _transcribe_inputs(args)
    except TranscriberError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def _transcribe_inputs(args: argparse.Namespace) -> int:
    language = normalize_language(args.language)
    device = resolve_device(args.device)
    engine = get_engine()
    resolved = resolve_model(
        backend=engine.name,
        preset=args.preset,
        explicit_model=args.model,
    )
    files = find_audio_files(args.input, recursive=args.recursive)
    if not files:
        print("No supported audio files found.", file=sys.stderr)
        return 1

    _print_run(engine.name, resolved.model_id, resolved.compute_type, device, len(files))
    for file_path in files:
        job = TranscriptionJob(
            audio_path=file_path,
            output_dir=args.output_dir,
            model=resolved.model_id,
            language=language,
            task=args.task,
            word_timestamps=args.word_timestamps,
            verbose=args.verbose,
            compute_type=resolved.compute_type,
            device=device,
        )
        output = transcribe(job, progress=print, engine=engine)
        print(f"Text: {output.text_path}")

    print(f"Finished. Output folder: {args.output_dir.expanduser().resolve()}")
    return 0


def _print_run(
    backend: str,
    model_id: str,
    compute_type: str | None,
    device: str,
    file_count: int,
) -> None:
    print(f"Backend: {backend}")
    print(f"Model: {model_id}")
    if compute_type:
        print(f"Compute: {compute_type}")
    if backend == FASTER_WHISPER_BACKEND:
        print(f"Device: {device}")
    print(f"Found {file_count} audio file(s).")


if __name__ == "__main__":
    raise SystemExit(main())
