from pathlib import Path

from mlx_transcriber.core import find_audio_files, format_srt_time, write_srt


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

