import sys
from pathlib import Path

import pytest

from mlx_transcriber.config import (
    app_description,
    app_subtitle,
    backend_for_platform,
    current_backend,
    describe_platform,
    ffmpeg_install_command,
    format_runtime_report,
    is_arch_linux,
    language_code,
    normalize_language,
    preset_labels,
    read_os_release,
    resolve_device,
    resolve_model,
    runtime_checks,
    runtime_ready,
    tk_install_command,
    ui_fonts,
)
from mlx_transcriber.errors import TranscriberError


def test_backends_follow_the_operating_system() -> None:
    assert backend_for_platform("darwin") == "mlx"
    assert backend_for_platform("linux") == "faster-whisper"
    with pytest.raises(TranscriberError, match="macOS and Linux"):
        backend_for_platform("win32")


def test_backend_can_be_overridden_for_a_shared_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLX_TRANSCRIBER_BACKEND", "mlx")
    assert current_backend() == "mlx"
    monkeypatch.setenv("MLX_TRANSCRIBER_BACKEND", "faster-whisper")
    assert current_backend() == "faster-whisper"
    monkeypatch.setenv("MLX_TRANSCRIBER_BACKEND", " ")
    monkeypatch.setattr(sys, "platform", "linux")
    assert current_backend() == "faster-whisper"


def test_backend_override_rejects_unknown_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLX_TRANSCRIBER_BACKEND", "cuda")
    with pytest.raises(TranscriberError, match="MLX_TRANSCRIBER_BACKEND"):
        current_backend()


def test_mac_presets_keep_the_mlx_models() -> None:
    assert resolve_model(backend="mlx", preset="balanced").model_id == (
        "mlx-community/whisper-large-v3-turbo"
    )
    low_memory = resolve_model(backend="mlx", preset="low-memory")
    assert low_memory.model_id == "mlx-community/whisper-large-v3-turbo-q4"
    assert low_memory.compute_type is None
    assert resolve_model(backend="mlx", preset="quality").model_id == "mlx-community/whisper-large-v3"


def test_linux_presets_use_faster_whisper() -> None:
    balanced = resolve_model(backend="faster-whisper", preset="balanced")
    low_memory = resolve_model(backend="faster-whisper", preset="low-memory")
    quality = resolve_model(backend="faster-whisper", preset="quality")

    assert balanced.model_id == "large-v3-turbo"
    assert balanced.compute_type is None
    assert low_memory.model_id == "large-v3-turbo"
    assert low_memory.compute_type == "int8"
    assert quality.model_id == "large-v3"
    assert quality.compute_type is None


def test_known_preset_models_translate_across_backends() -> None:
    translated = resolve_model(
        backend="faster-whisper",
        explicit_model="mlx-community/whisper-large-v3-turbo-q4",
    )
    assert translated.model_id == "large-v3-turbo"
    assert translated.compute_type == "int8"

    mac = resolve_model(backend="mlx", explicit_model="large-v3")
    assert mac.model_id == "mlx-community/whisper-large-v3"
    assert mac.compute_type is None


def test_explicit_model_wins_over_the_preset() -> None:
    resolved = resolve_model(
        backend="mlx",
        preset="quality",
        explicit_model="mlx-community/whisper-large-v3-turbo",
    )
    assert resolved.model_id == "mlx-community/whisper-large-v3-turbo"


def test_incompatible_model_ids_are_rejected() -> None:
    with pytest.raises(TranscriberError, match="MLX model"):
        resolve_model(backend="faster-whisper", explicit_model="mlx-community/whisper-tiny")
    with pytest.raises(TranscriberError, match="faster-whisper model"):
        resolve_model(backend="mlx", explicit_model="tiny")
    with pytest.raises(TranscriberError, match="faster-whisper model"):
        resolve_model(backend="mlx", explicit_model="Systran/faster-whisper-small")


def test_custom_linux_repo_passes_through() -> None:
    resolved = resolve_model(
        backend="faster-whisper",
        explicit_model="Systran/faster-whisper-small",
    )
    assert resolved.model_id == "Systran/faster-whisper-small"
    assert resolved.compute_type is None


def test_empty_custom_model_is_rejected() -> None:
    with pytest.raises(TranscriberError, match="model name"):
        resolve_model(backend="mlx", explicit_model="  ")


def test_mac_preset_labels_stay_unchanged() -> None:
    assert preset_labels("mlx") == [
        "Balanced - large-v3-turbo",
        "Low memory - large-v3-turbo-q4",
        "Quality - large-v3",
    ]


def test_linux_low_memory_label_names_the_quantization() -> None:
    assert preset_labels("faster-whisper")[1] == "Low memory - large-v3-turbo int8"


def test_language_names_and_codes() -> None:
    assert normalize_language(" Portuguese ") == "Portuguese"
    assert normalize_language(" auto ") is None
    assert normalize_language(None) is None
    assert language_code("Portuguese") == "pt"
    assert language_code("PT") == "pt"
    assert language_code("haitian creole") == "ht"
    assert language_code(None) is None
    with pytest.raises(TranscriberError, match="Unsupported language"):
        normalize_language("Klingon")


def test_device_env_is_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLX_TRANSCRIBER_DEVICE", "cpu")
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cuda") == "cuda"
    assert resolve_device(None) == "cpu"
    monkeypatch.setenv("MLX_TRANSCRIBER_DEVICE", "gpu")
    with pytest.raises(TranscriberError, match="MLX_TRANSCRIBER_DEVICE"):
        resolve_device("auto")


def test_copy_and_fonts_follow_the_backend() -> None:
    assert "Apple Silicon" in app_description("mlx")
    assert "Apple Silicon" in app_subtitle("mlx")
    assert "faster-whisper" in app_subtitle("faster-whisper")
    assert "Apple Silicon" not in app_subtitle("faster-whisper")
    assert ui_fonts("darwin") == ("Avenir Next", "Menlo")
    assert ui_fonts("linux") == ("DejaVu Sans", "DejaVu Sans Mono")


def test_arch_family_install_commands() -> None:
    arch = {"ID": "arch", "PRETTY_NAME": "Arch Linux"}
    endeavour = {"ID": "endeavouros", "ID_LIKE": "arch"}
    assert is_arch_linux(arch)
    assert is_arch_linux(endeavour)
    assert not is_arch_linux({"ID": "ubuntu", "ID_LIKE": "debian"})
    assert ffmpeg_install_command("linux", arch) == "sudo pacman -S --needed ffmpeg"
    assert ffmpeg_install_command("linux", endeavour) == "sudo pacman -S --needed ffmpeg"
    assert tk_install_command("linux", arch) == "sudo pacman -S --needed tk"
    assert ffmpeg_install_command("darwin", {}) == "brew install ffmpeg"
    assert ffmpeg_install_command("linux", {"ID": "ubuntu"}) == "sudo apt install ffmpeg"
    assert tk_install_command("linux", {"ID": "fedora"}) == "sudo dnf install python3-tkinter"


def test_read_os_release(tmp_path: Path) -> None:
    path = tmp_path / "os-release"
    path.write_text('ID="arch"\nPRETTY_NAME="Arch Linux"\n# comment\n\n', encoding="utf-8")
    assert read_os_release(path) == {"ID": "arch", "PRETTY_NAME": "Arch Linux"}
    assert describe_platform("linux", {"PRETTY_NAME": "Arch Linux"}) == "Arch Linux"
    assert describe_platform("darwin", {}) == "macOS"


def test_runtime_report_for_arch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("mlx_transcriber.config.current_backend", lambda: "faster-whisper")
    monkeypatch.setattr(
        "mlx_transcriber.config.read_os_release",
        lambda path=None: {"ID": "arch", "PRETTY_NAME": "Arch Linux"},
    )
    monkeypatch.setattr(
        "mlx_transcriber.config.module_installed",
        lambda name: name == "faster_whisper",
    )
    monkeypatch.setattr(
        "mlx_transcriber.config.shutil.which",
        lambda command: "/usr/bin/ffmpeg" if command == "ffmpeg" else None,
    )

    checks = runtime_checks()
    by_name = {check.name: check for check in checks}
    assert by_name["platform"].detail == "Arch Linux"
    assert by_name["backend"].detail == "faster-whisper"
    assert by_name["ffmpeg"].ok is True
    assert by_name["engine"].detail == "faster_whisper"
    assert by_name["tkinter"].ok is False
    assert "pacman" in by_name["tkinter"].detail
    assert by_name["model"].detail == "large-v3-turbo"
    assert by_name["nvidia"].ok is True
    assert runtime_ready(checks) is True
    assert format_runtime_report(checks).endswith("ready: yes")


def test_missing_ffmpeg_on_arch_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("mlx_transcriber.config.current_backend", lambda: "faster-whisper")
    monkeypatch.setattr(
        "mlx_transcriber.config.read_os_release",
        lambda path=None: {"ID": "arch"},
    )
    monkeypatch.setattr("mlx_transcriber.config.module_installed", lambda name: True)
    monkeypatch.setattr("mlx_transcriber.config.shutil.which", lambda command: None)

    checks = runtime_checks()
    ffmpeg = next(check for check in checks if check.name == "ffmpeg")
    assert ffmpeg.ok is False
    assert "sudo pacman -S --needed ffmpeg" in ffmpeg.detail
    assert runtime_ready(checks) is False
    assert format_runtime_report(checks).endswith("ready: no")


def test_package_dependencies_follow_the_platform() -> None:
    text = Path(__file__).parents[1].joinpath("pyproject.toml").read_text(encoding="utf-8")
    assert "mlx-whisper; sys_platform == 'darwin'" in text
    assert "faster-whisper>=1.1.0; sys_platform == 'linux'" in text


def test_mac_runtime_report_names_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mlx_transcriber.config.current_backend", lambda: "mlx")
    monkeypatch.setattr(
        "mlx_transcriber.config.module_installed",
        lambda name: name == "mlx_whisper",
    )
    monkeypatch.setattr(
        "mlx_transcriber.config.shutil.which",
        lambda command: "/opt/homebrew/bin/ffmpeg" if command == "ffmpeg" else None,
    )

    checks = runtime_checks()
    by_name = {check.name: check for check in checks}
    assert by_name["platform"].detail == "macOS"
    assert by_name["backend"].detail == "mlx"
    assert by_name["model"].detail == "mlx-community/whisper-large-v3-turbo"
    assert "nvidia" not in by_name
    assert by_name["tkinter"].ok is False
    assert "python-tk" in by_name["tkinter"].detail
    assert runtime_ready(checks) is True
