"""Transcription backends.

MLX and faster-whisper are imported inside the engine methods. Importing this
package does not require either native dependency to be installed.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Iterable, Protocol

from .config import (
    FASTER_WHISPER_BACKEND,
    MLX_BACKEND,
    current_backend,
    engine_install_message,
    ffmpeg_requirement_message,
    language_code,
)
from .errors import TranscriberError


class TranscriptionEngine(Protocol):
    name: str

    def transcribe(
        self,
        audio_path: Path,
        *,
        model: str,
        language: str | None,
        task: str,
        word_timestamps: bool,
        verbose: bool,
        compute_type: str | None,
        device: str,
    ) -> dict:
        """Return a Whisper-style result with text, segments, and language."""


class MlxEngine:
    """Apple Silicon backend. The call matches the original MLX Whisper usage."""

    name = MLX_BACKEND

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def transcribe(
        self,
        audio_path: Path,
        *,
        model: str,
        language: str | None,
        task: str,
        word_timestamps: bool,
        verbose: bool,
        compute_type: str | None,
        device: str,
    ) -> dict:
        del compute_type, device
        with self._lock:
            ensure_ffmpeg()
            mlx_whisper = _import_mlx()
            return mlx_whisper.transcribe(
                str(audio_path),
                path_or_hf_repo=model,
                language=language,
                task=task,
                word_timestamps=word_timestamps,
                verbose=verbose,
            )


class FasterWhisperEngine:
    """Linux backend. The loaded model is reused for the next file."""

    name = FASTER_WHISPER_BACKEND

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._key: tuple[str, str, str] | None = None

    def transcribe(
        self,
        audio_path: Path,
        *,
        model: str,
        language: str | None,
        task: str,
        word_timestamps: bool,
        verbose: bool,
        compute_type: str | None,
        device: str,
    ) -> dict:
        with self._lock:
            ensure_ffmpeg()
            code = language_code(language)
            device = device or "auto"
            compute = compute_type or "default"
            loaded = self._model_for(model, device, compute)
            try:
                # VAD stays off so segment timing follows the same Whisper path as MLX.
                segments, info = loaded.transcribe(
                    str(audio_path),
                    language=code,
                    task=task,
                    word_timestamps=word_timestamps,
                    vad_filter=False,
                )
                collected = []
                for segment in segments:
                    if verbose:
                        print(_verbose_line(segment))
                    collected.append(segment)
            except (RuntimeError, ValueError, OSError) as exc:
                raise TranscriberError(
                    f"Transcription failed for {audio_path.name}: {exc}"
                ) from exc
            return segments_to_payload(collected, info)

    def _model_for(self, model_id: str, device: str, compute_type: str):
        key = (model_id, device, compute_type)
        if self._model is not None and self._key == key:
            return self._model
        whisper_model = _import_faster_whisper()
        try:
            loaded = whisper_model(model_id, device=device, compute_type=compute_type)
        except (RuntimeError, ValueError, OSError) as exc:
            message = (
                f"Could not load {model_id} (device={device}, compute={compute_type}). {exc}"
            )
            if device in {"auto", "cuda"}:
                message += " Retry with --device cpu."
            raise TranscriberError(message) from exc
        self._model = loaded
        self._key = key
        return loaded


_engine: TranscriptionEngine | None = None
_engine_lock = threading.Lock()


def create_engine(backend: str | None = None) -> TranscriptionEngine:
    name = current_backend() if backend is None else backend
    if name == MLX_BACKEND:
        return MlxEngine()
    if name == FASTER_WHISPER_BACKEND:
        return FasterWhisperEngine()
    raise TranscriberError(
        f"Unknown backend: {name}. Expected '{MLX_BACKEND}' or '{FASTER_WHISPER_BACKEND}'."
    )


def get_engine() -> TranscriptionEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = create_engine()
        return _engine


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise TranscriberError(ffmpeg_requirement_message())


def segments_to_payload(segments: Iterable[object], info: object | None = None) -> dict:
    plain = [_segment_dict(segment, index) for index, segment in enumerate(segments)]
    text = "".join(segment["text"] for segment in plain)
    language = getattr(info, "language", None) if info is not None else None
    return {"text": text, "segments": plain, "language": language}


def _segment_dict(segment: object, index: int) -> dict:
    words = getattr(segment, "words", None)
    temperature = getattr(segment, "temperature", 0.0)
    payload = {
        "id": int(getattr(segment, "id", index)),
        "seek": int(getattr(segment, "seek", 0)),
        "start": float(getattr(segment, "start", 0.0)),
        "end": float(getattr(segment, "end", 0.0)),
        "text": str(getattr(segment, "text", "")),
        "tokens": [int(token) for token in (getattr(segment, "tokens", None) or [])],
        "temperature": None if temperature is None else float(temperature),
        "avg_logprob": float(getattr(segment, "avg_logprob", 0.0)),
        "compression_ratio": float(getattr(segment, "compression_ratio", 0.0)),
        "no_speech_prob": float(getattr(segment, "no_speech_prob", 0.0)),
    }
    if words:
        payload["words"] = [
            {
                "start": float(word.start),
                "end": float(word.end),
                "word": word.word,
                "probability": float(word.probability),
            }
            for word in words
        ]
    return payload


def _verbose_line(segment: object) -> str:
    start = float(getattr(segment, "start", 0.0))
    end = float(getattr(segment, "end", 0.0))
    text = str(getattr(segment, "text", "")).strip()
    return f"[{start:.2f} --> {end:.2f}] {text}"


def _import_mlx():
    try:
        import mlx_whisper
    except ImportError as exc:
        raise TranscriberError(engine_install_message(MLX_BACKEND)) from exc
    return mlx_whisper


def _import_faster_whisper():
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriberError(engine_install_message(FASTER_WHISPER_BACKEND)) from exc
    return WhisperModel
