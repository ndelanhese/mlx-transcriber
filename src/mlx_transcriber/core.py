from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

from .config import normalize_language, resolve_model

if TYPE_CHECKING:
    from .engines import TranscriptionEngine


AUDIO_EXTENSIONS = {
    ".aac",
    ".aif",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".ogg",
    ".opus",
    ".wav",
}


@dataclass(frozen=True)
class TranscriptionJob:
    audio_path: Path
    output_dir: Path
    model: str | None = None
    language: str | None = "Portuguese"
    task: str = "transcribe"
    word_timestamps: bool = False
    verbose: bool = False
    compute_type: str | None = None
    device: str = "auto"


@dataclass(frozen=True)
class TranscriptionOutput:
    audio_path: Path
    folder: Path
    text_path: Path
    srt_path: Path
    json_path: Path


def find_audio_files(paths: Iterable[Path], recursive: bool = False) -> list[Path]:
    files: list[Path] = []
    for raw_path in paths:
        path = raw_path.expanduser().resolve()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            files.append(path)
        elif path.is_dir():
            pattern = "**/*" if recursive else "*"
            files.extend(
                child
                for child in path.glob(pattern)
                if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS
            )
    return sorted(dict.fromkeys(files))


def format_srt_time(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def write_srt(segments: list[dict], path: Path) -> None:
    lines: list[str] = []
    subtitle_index = 1
    for segment in segments:
        text = " ".join(str(segment.get("text", "")).strip().split())
        if not text:
            continue
        start = format_srt_time(float(segment.get("start", 0)))
        end = format_srt_time(float(segment.get("end", 0)))
        lines.append(f"{subtitle_index}\n{start} --> {end}\n{text}\n")
        subtitle_index += 1
    path.write_text("\n".join(lines), encoding="utf-8")


def transcribe(
    job: TranscriptionJob,
    progress: Callable[[str], None] | None = None,
    engine: TranscriptionEngine | None = None,
) -> TranscriptionOutput:
    if engine is None:
        from .engines import get_engine

        engine = get_engine()

    language = normalize_language(job.language)
    model, compute_type = _model_for_job(job, engine.name)
    audio_path = job.audio_path.expanduser().resolve()
    output_root = job.output_dir.expanduser().resolve()
    target_folder = output_root / audio_path.stem
    target_folder.mkdir(parents=True, exist_ok=True)

    if progress:
        progress(f"Transcribing {audio_path.name}")

    result = engine.transcribe(
        audio_path,
        model=model,
        language=language,
        task=job.task,
        word_timestamps=job.word_timestamps,
        verbose=job.verbose,
        compute_type=compute_type,
        device=job.device,
    )

    text_path = target_folder / f"{audio_path.stem}.txt"
    srt_path = target_folder / f"{audio_path.stem}.srt"
    json_path = target_folder / f"{audio_path.stem}.json"

    text = str(result.get("text", "")).strip()
    segments = result.get("segments") or []

    text_path.write_text(text + "\n", encoding="utf-8")
    write_srt(segments, srt_path)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if progress:
        progress(f"Saved {target_folder}")

    return TranscriptionOutput(
        audio_path=audio_path,
        folder=target_folder,
        text_path=text_path,
        srt_path=srt_path,
        json_path=json_path,
    )


def _model_for_job(job: TranscriptionJob, backend: str) -> tuple[str, str | None]:
    if job.model:
        resolved = resolve_model(backend=backend, explicit_model=job.model)
    else:
        resolved = resolve_model(backend=backend, preset="balanced")
    compute_type = job.compute_type if job.compute_type is not None else resolved.compute_type
    return resolved.model_id, compute_type
