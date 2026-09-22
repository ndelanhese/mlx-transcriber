"""Platform selection, model presets, and install hints.

macOS uses MLX Whisper. Linux, including Arch Linux, uses faster-whisper.
Presets share one name on both systems and map to each backend's model id.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from .errors import TranscriberError
from .languages import language_code, normalize_language

__all__ = [
    "CUSTOM_PRESET_LABEL",
    "DEFAULT_PRESET",
    "PRESET_NAMES",
    "ResolvedModel",
    "RuntimeCheck",
    "TranscriberError",
    "app_description",
    "app_subtitle",
    "backend_for_platform",
    "choice_for_label",
    "current_backend",
    "describe_platform",
    "ffmpeg_install_command",
    "format_runtime_report",
    "is_arch_linux",
    "language_code",
    "normalize_language",
    "preset_labels",
    "read_os_release",
    "resolve_device",
    "resolve_model",
    "runtime_checks",
    "runtime_ready",
    "tk_install_command",
    "ui_fonts",
]

CUSTOM_PRESET_LABEL = "Custom model"
DEFAULT_PRESET = "balanced"
MLX_BACKEND = "mlx"
FASTER_WHISPER_BACKEND = "faster-whisper"
BACKENDS = (MLX_BACKEND, FASTER_WHISPER_BACKEND)
DEVICES = ("auto", "cpu", "cuda")
ARCH_DISTRO_IDS = {
    "arch",
    "archlinux",
    "arco",
    "archcraft",
    "artix",
    "cachyos",
    "endeavouros",
    "garuda",
    "manjaro",
}
DEBIAN_DISTRO_IDS = {"debian", "ubuntu", "linuxmint", "pop", "elementary", "zorin"}
FASTER_WHISPER_SIZES = {
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "distil-small.en",
    "medium",
    "medium.en",
    "distil-medium.en",
    "large-v1",
    "large-v2",
    "large-v3",
    "large",
    "distil-large-v2",
    "distil-large-v3",
    "large-v3-turbo",
    "turbo",
}
_REQUIRED_CHECKS = {"platform", "backend", "ffmpeg", "engine"}


@dataclass(frozen=True)
class ModelChoice:
    preset: str
    mlx_label: str
    linux_label: str
    mlx_model: str
    faster_model: str
    faster_compute_type: str | None = None

    def label(self, backend: str) -> str:
        if backend == MLX_BACKEND:
            return self.mlx_label
        if backend == FASTER_WHISPER_BACKEND:
            return self.linux_label
        raise TranscriberError(_unknown_backend_message(backend))

    def resolve(self, backend: str) -> ResolvedModel:
        if backend == MLX_BACKEND:
            return ResolvedModel(self.mlx_model, None)
        if backend == FASTER_WHISPER_BACKEND:
            return ResolvedModel(self.faster_model, self.faster_compute_type)
        raise TranscriberError(_unknown_backend_message(backend))


@dataclass(frozen=True)
class ResolvedModel:
    model_id: str
    compute_type: str | None = None


@dataclass(frozen=True)
class RuntimeCheck:
    name: str
    ok: bool
    detail: str


MODEL_CHOICES = (
    ModelChoice(
        preset="balanced",
        mlx_label="Balanced - large-v3-turbo",
        linux_label="Balanced - large-v3-turbo",
        mlx_model="mlx-community/whisper-large-v3-turbo",
        faster_model="large-v3-turbo",
    ),
    ModelChoice(
        preset="low-memory",
        mlx_label="Low memory - large-v3-turbo-q4",
        linux_label="Low memory - large-v3-turbo int8",
        mlx_model="mlx-community/whisper-large-v3-turbo-q4",
        faster_model="large-v3-turbo",
        faster_compute_type="int8",
    ),
    ModelChoice(
        preset="quality",
        mlx_label="Quality - large-v3",
        linux_label="Quality - large-v3",
        mlx_model="mlx-community/whisper-large-v3",
        faster_model="large-v3",
    ),
)

PRESET_NAMES = tuple(choice.preset for choice in MODEL_CHOICES)


def backend_for_platform(platform: str) -> str:
    if platform == "darwin":
        return MLX_BACKEND
    if platform == "linux":
        return FASTER_WHISPER_BACKEND
    raise TranscriberError(
        f"Unsupported platform: {platform}. This transcriber supports macOS and Linux."
    )


def current_backend() -> str:
    override = os.environ.get("MLX_TRANSCRIBER_BACKEND", "").strip().lower()
    if not override:
        return backend_for_platform(sys.platform)
    if override not in BACKENDS:
        names = ", ".join(BACKENDS)
        raise TranscriberError(f"MLX_TRANSCRIBER_BACKEND must be one of: {names}.")
    return override


def preset_labels(backend: str) -> list[str]:
    return [choice.label(backend) for choice in MODEL_CHOICES]


def choice_for_label(label: str, backend: str) -> ModelChoice:
    for choice in MODEL_CHOICES:
        if choice.label(backend) == label:
            return choice
    raise TranscriberError(f"Unknown model preset: {label}.")


def resolve_model(
    *,
    backend: str,
    preset: str = DEFAULT_PRESET,
    explicit_model: str | None = None,
) -> ResolvedModel:
    if backend not in BACKENDS:
        raise TranscriberError(_unknown_backend_message(backend))
    if explicit_model is not None:
        model_id = explicit_model.strip()
        if not model_id:
            raise TranscriberError("Enter a model name or choose a preset.")
        resolved = _resolve_explicit_model(model_id, backend)
    else:
        resolved = _choice_for_preset(preset).resolve(backend)
    _reject_incompatible_model(resolved.model_id, backend)
    return resolved


def resolve_device(requested: str | None = None) -> str:
    if requested and requested != "auto":
        return _valid_device(requested, "Device")
    env = os.environ.get("MLX_TRANSCRIBER_DEVICE", "").strip().lower()
    if not env or env == "auto":
        return "auto"
    return _valid_device(env, "MLX_TRANSCRIBER_DEVICE")


def app_description(backend: str) -> str:
    if backend == MLX_BACKEND:
        return "Local batch audio transcription for Apple Silicon using MLX Whisper."
    return "Local batch audio transcription for Linux using faster-whisper."


def app_subtitle(backend: str) -> str:
    if backend == MLX_BACKEND:
        return "Local Apple Silicon transcription with text, SRT, and JSON output."
    return "Local transcription with faster-whisper. Text, SRT, and JSON output."


def ui_fonts(platform: str) -> tuple[str, str]:
    if platform == "darwin":
        return "Avenir Next", "Menlo"
    return "DejaVu Sans", "DejaVu Sans Mono"


def read_os_release(path: Path | None = None) -> dict[str, str]:
    file_path = path or Path("/etc/os-release")
    if not file_path.is_file():
        return {}
    info: dict[str, str] = {}
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        info[key] = value.strip().strip('"').strip("'")
    return info


def is_arch_linux(os_release: dict[str, str]) -> bool:
    identifiers = {os_release.get("ID", "").lower()}
    like = os_release.get("ID_LIKE", "").lower().replace(",", " ")
    identifiers.update(part for part in like.split() if part)
    return bool(identifiers & ARCH_DISTRO_IDS)


def describe_platform(
    platform: str | None = None,
    os_release: dict[str, str] | None = None,
) -> str:
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        return "macOS"
    info = read_os_release() if os_release is None else os_release
    return info.get("PRETTY_NAME") or info.get("ID") or platform


def ffmpeg_install_command(platform: str, os_release: dict[str, str] | None = None) -> str:
    if platform == "darwin":
        return "brew install ffmpeg"
    info = {} if os_release is None else os_release
    if is_arch_linux(info):
        return "sudo pacman -S --needed ffmpeg"
    distro = info.get("ID", "").lower()
    if distro in DEBIAN_DISTRO_IDS:
        return "sudo apt install ffmpeg"
    if distro == "fedora":
        return "sudo dnf install ffmpeg"
    return "Install ffmpeg from your distribution packages and make sure it is on PATH."


def tk_install_command(platform: str, os_release: dict[str, str] | None = None) -> str:
    if platform == "darwin":
        return "brew install python-tk"
    info = {} if os_release is None else os_release
    if is_arch_linux(info):
        return "sudo pacman -S --needed tk"
    distro = info.get("ID", "").lower()
    if distro in DEBIAN_DISTRO_IDS:
        return "sudo apt install python3-tk"
    if distro == "fedora":
        return "sudo dnf install python3-tkinter"
    return "Install the Tk bindings for Python."


def ffmpeg_requirement_message(platform: str | None = None) -> str:
    platform = sys.platform if platform is None else platform
    os_release = read_os_release() if platform == "linux" else {}
    command = ffmpeg_install_command(platform, os_release)
    return f"ffmpeg is required. Install it with: {command}"


def tk_requirement_message(platform: str | None = None) -> str:
    platform = sys.platform if platform is None else platform
    os_release = read_os_release() if platform == "linux" else {}
    command = tk_install_command(platform, os_release)
    return f"Desktop UI requires tkinter. Install it with: {command}"


def engine_install_message(backend: str) -> str:
    if backend == MLX_BACKEND:
        return "MLX Whisper is not installed. Install it with: pip install mlx-whisper"
    command = "pip install 'faster-whisper>=1.1.0'"
    if sys.platform == "linux" and is_arch_linux(read_os_release()):
        return (
            "faster-whisper is not installed. From the project virtualenv run: "
            f"{command}. System packages: sudo pacman -S --needed python python-pip ffmpeg tk"
        )
    return f"faster-whisper is not installed. Install it with: {command}"


def engine_module_name(backend: str) -> str:
    if backend == MLX_BACKEND:
        return "mlx_whisper"
    if backend == FASTER_WHISPER_BACKEND:
        return "faster_whisper"
    raise TranscriberError(_unknown_backend_message(backend))


def module_installed(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def runtime_checks() -> list[RuntimeCheck]:
    checks = [RuntimeCheck("python", True, sys.version.split()[0])]
    try:
        backend = current_backend()
    except TranscriberError as exc:
        checks.append(RuntimeCheck("platform", False, str(exc)))
        return checks

    checks.append(RuntimeCheck("platform", True, describe_platform()))
    checks.append(RuntimeCheck("backend", True, backend))
    checks.extend(_tool_checks(backend))
    resolved = resolve_model(backend=backend, preset=DEFAULT_PRESET)
    model = resolved.model_id
    if resolved.compute_type:
        model = f"{model} ({resolved.compute_type})"
    checks.append(RuntimeCheck("model", True, model))
    return checks


def runtime_ready(checks: list[RuntimeCheck]) -> bool:
    seen = {check.name: check.ok for check in checks}
    return all(seen.get(name, False) for name in _REQUIRED_CHECKS)


def format_runtime_report(checks: list[RuntimeCheck]) -> str:
    lines = [f"{check.name}: {check.detail}" for check in checks]
    lines.append("ready: yes" if runtime_ready(checks) else "ready: no")
    return "\n".join(lines)


def _tool_checks(backend: str) -> list[RuntimeCheck]:
    checks: list[RuntimeCheck] = []
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        checks.append(RuntimeCheck("ffmpeg", True, ffmpeg))
    else:
        checks.append(RuntimeCheck("ffmpeg", False, ffmpeg_requirement_message()))

    module_name = engine_module_name(backend)
    if module_installed(module_name):
        checks.append(RuntimeCheck("engine", True, module_name))
    else:
        checks.append(RuntimeCheck("engine", False, engine_install_message(backend)))

    if module_installed("tkinter"):
        checks.append(RuntimeCheck("tkinter", True, "available"))
    else:
        checks.append(RuntimeCheck("tkinter", False, tk_requirement_message()))

    if backend == FASTER_WHISPER_BACKEND:
        checks.append(RuntimeCheck("device", True, resolve_device("auto")))
        nvidia = shutil.which("nvidia-smi")
        detail = nvidia if nvidia else "no nvidia-smi; CPU transcription still works"
        checks.append(RuntimeCheck("nvidia", True, detail))
    return checks


def _choice_for_preset(preset: str) -> ModelChoice:
    for choice in MODEL_CHOICES:
        if choice.preset == preset:
            return choice
    known = ", ".join(PRESET_NAMES)
    raise TranscriberError(f"Unknown preset: {preset}. Choose one of: {known}.")


def _resolve_explicit_model(model_id: str, backend: str) -> ResolvedModel:
    for choice in MODEL_CHOICES:
        if model_id == choice.mlx_model:
            return choice.resolve(backend)
    for choice in MODEL_CHOICES:
        if model_id == choice.faster_model and choice.faster_compute_type is None:
            return choice.resolve(backend)
    return ResolvedModel(model_id)


def _reject_incompatible_model(model_id: str, backend: str) -> None:
    if backend == FASTER_WHISPER_BACKEND and model_id.startswith("mlx-community/"):
        raise TranscriberError(
            f"{model_id} is an MLX model. On Linux, choose a preset or pass a "
            "faster-whisper model such as large-v3-turbo."
        )
    if backend == MLX_BACKEND and (
        model_id in FASTER_WHISPER_SIZES or "faster-whisper" in model_id
    ):
        raise TranscriberError(
            f"{model_id} is a faster-whisper model. On macOS, choose a preset or pass an "
            "MLX repo such as mlx-community/whisper-large-v3-turbo."
        )


def _valid_device(value: str, label: str) -> str:
    if value not in DEVICES:
        names = ", ".join(DEVICES)
        raise TranscriberError(f"{label} must be one of: {names}.")
    return value


def _unknown_backend_message(backend: str) -> str:
    names = ", ".join(BACKENDS)
    return f"Unknown backend: {backend}. Expected one of: {names}."
