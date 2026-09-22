import builtins
import sys
from pathlib import Path

import pytest

from mlx_transcriber.cli import main
from mlx_transcriber.desktop import main as desktop_main


class FakeEngine:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[dict] = []

    def transcribe(self, audio_path: Path, **kwargs):
        self.calls.append({"audio_path": audio_path, **kwargs})
        return {
            "text": " ola ",
            "segments": [{"start": 0.0, "end": 1.25, "text": " ola"}],
            "language": "pt",
        }


def test_cli_uses_mlx_models_for_the_mac_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = _audio(tmp_path)
    engine = FakeEngine("mlx")
    monkeypatch.setattr("mlx_transcriber.cli.get_engine", lambda: engine)

    code = main(
        [
            str(audio),
            "--output-dir",
            str(tmp_path / "out"),
            "--preset",
            "low-memory",
            "--word-timestamps",
        ]
    )

    assert code == 0
    kwargs = engine.calls[0]
    assert kwargs["model"] == "mlx-community/whisper-large-v3-turbo-q4"
    assert kwargs["compute_type"] is None
    assert kwargs["language"] == "Portuguese"
    assert kwargs["word_timestamps"] is True
    output = capsys.readouterr().out
    assert "Backend: mlx" in output
    assert "Apple Silicon" not in output
    text = tmp_path / "out" / "interview" / "interview.txt"
    assert text.read_text(encoding="utf-8") == "ola\n"


def test_cli_uses_int8_for_linux_low_memory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = _audio(tmp_path)
    engine = FakeEngine("faster-whisper")
    monkeypatch.setattr("mlx_transcriber.cli.get_engine", lambda: engine)
    monkeypatch.setenv("MLX_TRANSCRIBER_DEVICE", "cpu")

    code = main([str(audio), "--output-dir", str(tmp_path / "out"), "--preset", "low-memory"])

    assert code == 0
    kwargs = engine.calls[0]
    assert kwargs["model"] == "large-v3-turbo"
    assert kwargs["compute_type"] == "int8"
    assert kwargs["device"] == "cpu"
    output = capsys.readouterr().out
    assert "Backend: faster-whisper" in output
    assert "Compute: int8" in output
    assert "Device: cpu" in output


def test_explicit_device_overrides_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = FakeEngine("faster-whisper")
    monkeypatch.setattr("mlx_transcriber.cli.get_engine", lambda: engine)
    monkeypatch.setenv("MLX_TRANSCRIBER_DEVICE", "cpu")

    code = main([str(_audio(tmp_path)), "--device", "cuda"])

    assert code == 0
    assert engine.calls[0]["device"] == "cuda"


def test_mlx_model_id_is_translated_on_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    engine = FakeEngine("faster-whisper")
    monkeypatch.setattr("mlx_transcriber.cli.get_engine", lambda: engine)

    code = main(
        [
            str(_audio(tmp_path)),
            "--model",
            "mlx-community/whisper-large-v3-turbo-q4",
        ]
    )

    assert code == 0
    assert engine.calls[0]["model"] == "large-v3-turbo"
    assert engine.calls[0]["compute_type"] == "int8"


def test_faster_whisper_size_is_translated_on_mac(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = FakeEngine("mlx")
    monkeypatch.setattr("mlx_transcriber.cli.get_engine", lambda: engine)

    code = main([str(_audio(tmp_path)), "--model", "large-v3"])

    assert code == 0
    assert engine.calls[0]["model"] == "mlx-community/whisper-large-v3"


def test_unknown_mlx_repo_fails_on_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    engine = FakeEngine("faster-whisper")
    monkeypatch.setattr("mlx_transcriber.cli.get_engine", lambda: engine)

    code = main([str(_audio(tmp_path)), "--model", "mlx-community/whisper-tiny"])

    assert code == 1
    assert engine.calls == []
    assert "MLX model" in capsys.readouterr().err


def test_unknown_language_fails_before_transcription(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    engine = FakeEngine("mlx")
    monkeypatch.setattr("mlx_transcriber.cli.get_engine", lambda: engine)

    code = main([str(_audio(tmp_path)), "--language", "Klingon"])

    assert code == 1
    assert engine.calls == []
    assert "Unsupported language" in capsys.readouterr().err


def test_cli_reports_no_audio(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([str(empty)]) == 1
    assert "No supported audio files found." in capsys.readouterr().err


def test_cli_requires_an_input() -> None:
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_help_uses_the_selected_backend(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("MLX_TRANSCRIBER_BACKEND", "mlx")
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "Apple Silicon" in capsys.readouterr().out

    monkeypatch.setenv("MLX_TRANSCRIBER_BACKEND", "faster-whisper")
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert "faster-whisper" in capsys.readouterr().out


def test_check_reports_ready(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from mlx_transcriber.config import RuntimeCheck

    monkeypatch.setattr(
        "mlx_transcriber.cli.runtime_checks",
        lambda: [
            RuntimeCheck("platform", True, "Arch Linux"),
            RuntimeCheck("backend", True, "faster-whisper"),
            RuntimeCheck("ffmpeg", True, "/usr/bin/ffmpeg"),
            RuntimeCheck("engine", True, "faster_whisper"),
        ],
    )

    assert main(["--check"]) == 0
    output = capsys.readouterr().out
    assert "Arch Linux" in output
    assert "ready: yes" in output


def test_desktop_explains_missing_tk_on_arch(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "tkinter":
            raise ModuleNotFoundError("No module named 'tkinter'", name="tkinter")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        "mlx_transcriber.config.read_os_release",
        lambda path=None: {"ID": "arch"},
    )
    monkeypatch.delitem(sys.modules, "mlx_transcriber.ui", raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded)

    with pytest.raises(SystemExit) as exc:
        desktop_main()

    assert exc.value.code == 1
    assert "sudo pacman -S --needed tk" in capsys.readouterr().err


def _audio(tmp_path: Path) -> Path:
    audio = tmp_path / "interview.mp3"
    audio.write_bytes(b"audio")
    return audio
