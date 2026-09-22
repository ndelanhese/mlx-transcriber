import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlx_transcriber.engines import (
    FasterWhisperEngine,
    MlxEngine,
    create_engine,
    segments_to_payload,
)
from mlx_transcriber.errors import TranscriberError


def test_import_does_not_load_native_backends() -> None:
    import mlx_transcriber
    import mlx_transcriber.cli
    import mlx_transcriber.config
    import mlx_transcriber.core
    import mlx_transcriber.engines

    assert mlx_transcriber.__version__ == "0.2.0"
    assert "mlx_whisper" not in sys.modules
    assert "faster_whisper" not in sys.modules
    assert mlx_transcriber.cli
    assert mlx_transcriber.config
    assert mlx_transcriber.core
    assert mlx_transcriber.engines


def test_create_engine_is_lazy() -> None:
    assert create_engine("mlx").name == "mlx"
    assert create_engine("faster-whisper").name == "faster-whisper"
    assert "mlx_whisper" not in sys.modules
    assert "faster_whisper" not in sys.modules
    with pytest.raises(TranscriberError, match="Unknown backend"):
        create_engine("cuda")


def test_mlx_engine_keeps_the_original_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio = tmp_path / "interview.mp3"
    audio.write_bytes(b"audio")
    calls: list[tuple[str, dict]] = []

    def transcribe(path: str, **kwargs):
        calls.append((path, kwargs))
        return {"text": " hello", "segments": [], "language": "Portuguese"}

    module = types.ModuleType("mlx_whisper")
    module.transcribe = transcribe
    monkeypatch.setitem(sys.modules, "mlx_whisper", module)
    monkeypatch.setattr("mlx_transcriber.engines.shutil.which", lambda command: "/usr/bin/ffmpeg")

    result = MlxEngine().transcribe(
        audio,
        model="mlx-community/whisper-large-v3-turbo",
        language="Portuguese",
        task="transcribe",
        word_timestamps=True,
        verbose=False,
        compute_type="int8",
        device="cuda",
    )

    path, kwargs = calls[0]
    assert path == str(audio)
    assert kwargs == {
        "path_or_hf_repo": "mlx-community/whisper-large-v3-turbo",
        "language": "Portuguese",
        "task": "transcribe",
        "word_timestamps": True,
        "verbose": False,
    }
    assert result["language"] == "Portuguese"


def test_faster_whisper_engine_normalizes_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = tmp_path / "interview.mp3"
    audio.write_bytes(b"audio")
    created: list[tuple[str, str, str]] = []

    class WhisperModel:
        def __init__(self, model_id: str, device: str, compute_type: str) -> None:
            created.append((model_id, device, compute_type))

        def transcribe(self, path: str, **kwargs):
            assert path == str(audio)
            assert kwargs["language"] == "pt"
            assert kwargs["task"] == "transcribe"
            assert kwargs["word_timestamps"] is True
            assert kwargs["vad_filter"] is False
            word = SimpleNamespace(start=0.0, end=0.4, word=" ola", probability=0.8)
            segment = SimpleNamespace(
                id=0,
                seek=0,
                start=0.0,
                end=1.25,
                text=" ola",
                tokens=[10],
                avg_logprob=-0.2,
                compression_ratio=1.1,
                no_speech_prob=0.01,
                words=[word],
                temperature=0.0,
            )
            return [segment], SimpleNamespace(language="pt")

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setattr("mlx_transcriber.engines.shutil.which", lambda command: "/usr/bin/ffmpeg")

    engine = FasterWhisperEngine()
    kwargs = {
        "model": "large-v3-turbo",
        "language": "Portuguese",
        "task": "transcribe",
        "word_timestamps": True,
        "verbose": True,
        "compute_type": "int8",
        "device": "cpu",
    }
    result = engine.transcribe(audio, **kwargs)
    engine.transcribe(audio, **kwargs)

    assert created == [("large-v3-turbo", "cpu", "int8")]
    assert result["text"] == " ola"
    assert result["language"] == "pt"
    assert result["segments"][0]["words"] == [
        {"start": 0.0, "end": 0.4, "word": " ola", "probability": 0.8}
    ]
    assert json.dumps(result)
    assert "ola" in capsys.readouterr().out


def test_gpu_load_failure_suggests_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio = tmp_path / "interview.mp3"
    audio.write_bytes(b"audio")

    class WhisperModel:
        def __init__(self, model_id: str, device: str, compute_type: str) -> None:
            raise RuntimeError(f"cuda unavailable for {model_id}")

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setattr("mlx_transcriber.engines.shutil.which", lambda command: "/usr/bin/ffmpeg")

    with pytest.raises(TranscriberError, match="--device cpu"):
        FasterWhisperEngine().transcribe(
            audio,
            model="large-v3-turbo",
            language="Portuguese",
            task="transcribe",
            word_timestamps=False,
            verbose=False,
            compute_type=None,
            device="auto",
        )


def test_segments_without_words_omit_the_word_list() -> None:
    segment = SimpleNamespace(
        id=1,
        seek=2,
        start=1.0,
        end=2.0,
        text="done",
        tokens=[],
        temperature=None,
        avg_logprob=-0.5,
        compression_ratio=1.0,
        no_speech_prob=0.2,
        words=None,
    )
    payload = segments_to_payload([segment], SimpleNamespace(language="pt"))
    assert "words" not in payload["segments"][0]
    assert payload["segments"][0]["temperature"] is None
    assert payload["text"] == "done"


def test_missing_ffmpeg_mentions_arch_packages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio = tmp_path / "interview.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("mlx_transcriber.engines.shutil.which", lambda command: None)
    monkeypatch.setattr(
        "mlx_transcriber.config.read_os_release",
        lambda path=None: {"ID": "arch"},
    )

    with pytest.raises(TranscriberError, match="sudo pacman -S --needed ffmpeg"):
        MlxEngine().transcribe(
            audio,
            model="mlx-community/whisper-large-v3-turbo",
            language="Portuguese",
            task="transcribe",
            word_timestamps=False,
            verbose=False,
            compute_type=None,
            device="auto",
        )


def test_missing_linux_engine_mentions_pacman(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio = tmp_path / "interview.mp3"
    audio.write_bytes(b"audio")
    real_import = __import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "faster_whisper":
            raise ImportError("faster_whisper is unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delitem(sys.modules, "faster_whisper", raising=False)
    monkeypatch.setattr("builtins.__import__", guarded)
    monkeypatch.setattr("mlx_transcriber.engines.shutil.which", lambda command: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "mlx_transcriber.config.read_os_release",
        lambda path=None: {"ID": "arch"},
    )

    with pytest.raises(TranscriberError, match="pacman"):
        FasterWhisperEngine().transcribe(
            audio,
            model="large-v3-turbo",
            language=None,
            task="transcribe",
            word_timestamps=False,
            verbose=False,
            compute_type=None,
            device="cpu",
        )
