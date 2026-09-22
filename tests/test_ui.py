import pytest

tk = pytest.importorskip("tkinter")
from tkinter import ttk

from mlx_transcriber.errors import TranscriberError
from mlx_transcriber.ui import TranscriberApp


def _can_open_window() -> bool:
    try:
        root = tk.Tk()
    except tk.TclError:
        return False
    root.destroy()
    return True


pytestmark = pytest.mark.skipif(not _can_open_window(), reason="Tk has no display")


def test_linux_window_uses_faster_whisper_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLX_TRANSCRIBER_BACKEND", raising=False)
    monkeypatch.delenv("MLX_TRANSCRIBER_DEVICE", raising=False)
    monkeypatch.setattr("mlx_transcriber.ui.sys.platform", "linux")
    monkeypatch.setattr("mlx_transcriber.ui.current_backend", lambda: "faster-whisper")
    app = TranscriberApp()
    try:
        app.withdraw()
        app.update()
        assert app.title() == "MLX Transcriber"
        assert app.ui_font == "DejaVu Sans"
        assert app.mono_font == "DejaVu Sans Mono"
        assert any("faster-whisper" in text for text in _texts(app))
        boxes = _comboboxes(app)
        assert len(boxes) == 3
        assert boxes[-1].cget("values") == ("auto", "cpu", "cuda")
        app.model_preset.set("Low memory - large-v3-turbo int8")
        resolved = app._resolved_model()
        assert resolved.model_id == "large-v3-turbo"
        assert resolved.compute_type == "int8"
    finally:
        app.destroy()


def test_mac_window_keeps_the_apple_silicon_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlx_transcriber.ui.sys.platform", "darwin")
    monkeypatch.setattr("mlx_transcriber.ui.current_backend", lambda: "mlx")
    app = TranscriberApp()
    try:
        app.withdraw()
        app.update()
        assert app.ui_font == "Avenir Next"
        assert app.mono_font == "Menlo"
        texts = _texts(app)
        assert "Local Apple Silicon transcription with text, SRT, and JSON output." in texts
        assert not any(text == "Device" for text in texts)
        boxes = _comboboxes(app)
        assert len(boxes) == 2
        assert "Low memory - large-v3-turbo-q4" in boxes[0].cget("values")
        app.model_preset.set("Low memory - large-v3-turbo-q4")
        resolved = app._resolved_model()
        assert resolved.model_id == "mlx-community/whisper-large-v3-turbo-q4"
        assert resolved.compute_type is None
    finally:
        app.destroy()


def test_start_without_audio_reports_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlx_transcriber.ui.current_backend", lambda: "faster-whisper")
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mlx_transcriber.ui.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )
    app = TranscriberApp()
    try:
        app.withdraw()
        app.model_preset.set("Custom model")
        app.custom_model.set("  ")
        app._start()
        assert errors == [("Cannot start", "Enter a model name or choose a preset.")]
        assert app.worker is None

        errors.clear()
        app.model_preset.set("Balanced - large-v3-turbo")
        app._start()
        assert errors[0][0] == "No audio files"
        assert app.worker is None
    finally:
        app.destroy()


def test_linux_start_transcribes_with_the_selected_preset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"x")
    calls: list[dict] = []

    class Engine:
        name = "faster-whisper"

        def transcribe(self, audio_path, **kwargs):
            calls.append(kwargs)
            return {
                "text": "ok",
                "segments": [{"start": 0.0, "end": 1.0, "text": "ok"}],
                "language": "pt",
            }

    monkeypatch.setattr("mlx_transcriber.ui.current_backend", lambda: "faster-whisper")
    monkeypatch.setattr("mlx_transcriber.ui.create_engine", lambda backend: Engine())
    app = TranscriberApp()
    try:
        app.withdraw()
        app._add_paths([audio])
        app.output_dir.set(str(tmp_path / "out"))
        app.model_preset.set("Low memory - large-v3-turbo int8")
        app.device.set("cpu")
        app._start()
        assert app.worker is not None
        _wait_for_worker(app)
        app._drain_events()

        assert calls[0]["model"] == "large-v3-turbo"
        assert calls[0]["compute_type"] == "int8"
        assert calls[0]["device"] == "cpu"
        assert calls[0]["language"] == "Portuguese"
        text = tmp_path / "out" / "voice" / "voice.txt"
        assert text.read_text(encoding="utf-8") == "ok\n"
        log = app.log.get("1.0", "end")
        assert "Backend: faster-whisper" in log
        assert "Finished." in log
        assert app.start_button.instate(["disabled"]) is False
    finally:
        app.destroy()


def test_mac_start_uses_the_mlx_low_memory_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"x")
    calls: list[dict] = []

    class Engine:
        name = "mlx"

        def transcribe(self, audio_path, **kwargs):
            calls.append(kwargs)
            return {"text": "ok", "segments": [], "language": "Portuguese"}

    monkeypatch.setattr("mlx_transcriber.ui.sys.platform", "darwin")
    monkeypatch.setattr("mlx_transcriber.ui.current_backend", lambda: "mlx")
    monkeypatch.setattr("mlx_transcriber.ui.create_engine", lambda backend: Engine())
    app = TranscriberApp()
    try:
        app.withdraw()
        app._add_paths([audio])
        app.output_dir.set(str(tmp_path / "out"))
        app.model_preset.set("Low memory - large-v3-turbo-q4")
        app._start()
        _wait_for_worker(app)
        app._drain_events()

        assert calls[0]["model"] == "mlx-community/whisper-large-v3-turbo-q4"
        assert calls[0]["compute_type"] is None
        assert calls[0]["language"] == "Portuguese"
        log = app.log.get("1.0", "end")
        assert "Backend: mlx" in log
        assert "Device:" not in log
        assert "Finished." in log
    finally:
        app.destroy()


def test_custom_mlx_model_is_rejected_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlx_transcriber.ui.current_backend", lambda: "faster-whisper")
    app = TranscriberApp()
    try:
        app.withdraw()
        app.model_preset.set("Custom model")
        app.custom_model.set("mlx-community/whisper-tiny")
        with pytest.raises(TranscriberError, match="MLX model"):
            app._resolved_model()
    finally:
        app.destroy()


def _wait_for_worker(app: TranscriberApp) -> None:
    for _ in range(50):
        app.update()
        assert app.worker is not None
        app.worker.join(timeout=0.05)
        if not app.worker.is_alive():
            return
    raise AssertionError("transcription worker did not finish")


def _texts(widget: tk.Misc) -> list[str]:
    texts: list[str] = []
    for child in widget.winfo_children():
        if isinstance(child, ttk.Label):
            texts.append(str(child.cget("text")))
        texts.extend(_texts(child))
    return texts


def _comboboxes(widget: tk.Misc) -> list[ttk.Combobox]:
    boxes: list[ttk.Combobox] = []
    for child in widget.winfo_children():
        if isinstance(child, ttk.Combobox):
            boxes.append(child)
        boxes.extend(_comboboxes(child))
    return boxes
