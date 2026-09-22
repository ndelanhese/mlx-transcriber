import json
from pathlib import Path

import pytest

from mlx_transcriber.core import TranscriptionJob, find_audio_files, format_srt_time, transcribe, write_srt
from mlx_transcriber.errors import TranscriberError


def test_format_srt_time() -> None:
    assert format_srt_time(0) == "00:00:00,000"
    assert format_srt_time(65.432) == "00:01:05,432"
    assert format_srt_time(3661.005) == "01:01:01,005"


def test_write_srt_skips_empty_segments(tmp_path: Path) -> None:
    output = tmp_path / "sample.srt"
    write_srt(
        [
            {"start": 0, "end": 1.25, "text": " Hello world "},
            {"start": 2, "end": 3, "text": "   "},
            {"start": 4, "end": 5.5, "text": "Done"},
        ],
        output,
    )

    assert output.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,250\nHello world\n\n"
        "2\n00:00:04,000 --> 00:00:05,500\nDone\n"
    )


def test_find_audio_files_deduplicates_and_filters(tmp_path: Path) -> None:
    audio = tmp_path / "voice.mp3"
    nested = tmp_path / "nested"
    nested.mkdir()
    nested_audio = nested / "call.wav"
    ignored = tmp_path / "notes.txt"
    audio.write_text("x")
    nested_audio.write_text("x")
    ignored.write_text("x")

    assert find_audio_files([tmp_path], recursive=False) == [audio]
    assert find_audio_files([tmp_path, audio], recursive=True) == [nested_audio, audio]


class _Engine:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[dict] = []

    def transcribe(self, audio_path: Path, **kwargs):
        self.calls.append(kwargs)
        return {
            "text": " ola ",
            "segments": [{"start": 0.0, "end": 1.25, "text": " ola"}],
            "language": "pt",
        }


def test_transcribe_writes_the_same_output_files(tmp_path: Path) -> None:
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"x")
    engine = _Engine("mlx")
    output = transcribe(
        TranscriptionJob(
            audio_path=audio,
            output_dir=tmp_path / "out",
            model="mlx-community/whisper-large-v3-turbo",
            language="Portuguese",
        ),
        engine=engine,
    )

    assert engine.calls[0]["model"] == "mlx-community/whisper-large-v3-turbo"
    assert engine.calls[0]["language"] == "Portuguese"
    assert engine.calls[0]["compute_type"] is None
    assert output.text_path.read_text(encoding="utf-8") == "ola\n"
    assert output.srt_path.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,250\nola\n"
    )
    saved = json.loads(output.json_path.read_text(encoding="utf-8"))
    assert saved["text"] == " ola "


def test_transcribe_resolves_the_linux_default(tmp_path: Path) -> None:
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"x")
    engine = _Engine("faster-whisper")
    transcribe(
        TranscriptionJob(audio_path=audio, output_dir=tmp_path / "out", language="Portuguese"),
        engine=engine,
    )

    assert engine.calls[0]["model"] == "large-v3-turbo"
    assert engine.calls[0]["compute_type"] is None
    assert engine.calls[0]["language"] == "Portuguese"


def test_transcribe_keeps_an_explicit_compute_type(tmp_path: Path) -> None:
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"x")
    engine = _Engine("faster-whisper")
    transcribe(
        TranscriptionJob(
            audio_path=audio,
            output_dir=tmp_path / "out",
            model="large-v3-turbo",
            compute_type="int8",
        ),
        engine=engine,
    )

    assert engine.calls[0]["model"] == "large-v3-turbo"
    assert engine.calls[0]["compute_type"] == "int8"


def test_transcribe_rejects_an_unknown_language_before_the_engine(tmp_path: Path) -> None:
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"x")
    engine = _Engine("mlx")
    with pytest.raises(TranscriberError, match="Unsupported language"):
        transcribe(
            TranscriptionJob(audio_path=audio, output_dir=tmp_path / "out", language="Klingon"),
            engine=engine,
        )
    assert engine.calls == []

