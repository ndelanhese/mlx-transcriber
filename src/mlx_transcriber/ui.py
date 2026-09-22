from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from .config import (
    CUSTOM_PRESET_LABEL,
    FASTER_WHISPER_BACKEND,
    app_subtitle,
    choice_for_label,
    current_backend,
    normalize_language,
    preset_labels,
    resolve_device,
    resolve_model,
    ui_fonts,
)
from .core import (
    AUDIO_EXTENSIONS,
    TranscriptionJob,
    find_audio_files,
    transcribe,
)
from .engines import create_engine
from .errors import TranscriberError


class TranscriberApp(tk.Tk):
    def __init__(self) -> None:
        backend = current_backend()
        initial_device = resolve_device("auto")
        super().__init__()
        self.backend = backend
        self.title("MLX Transcriber")
        self.geometry("920x660")
        self.minsize(760, 560)

        self.selected_paths: list[Path] = []
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.ui_font, self.mono_font = ui_fonts(sys.platform)
        labels = preset_labels(self.backend)

        self.output_dir = tk.StringVar(value=str(Path.cwd() / "transcripts"))
        self.language = tk.StringVar(value="Portuguese")
        self.task = tk.StringVar(value="transcribe")
        self.model_preset = tk.StringVar(value=labels[0])
        self.custom_model = tk.StringVar(value="")
        self.device = tk.StringVar(value=initial_device)
        self.recursive = tk.BooleanVar(value=True)
        self.word_timestamps = tk.BooleanVar(value=False)

        self._build_ui(labels)
        self.after(100, self._drain_events)

    def _build_ui(self, labels: list[str]) -> None:
        self.configure(bg="#f6f2ea")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#f6f2ea")
        style.configure("Panel.TFrame", background="#fbf8f1", relief="solid", borderwidth=1)
        style.configure("TLabel", background="#f6f2ea", foreground="#23201c", font=(self.ui_font, 13))
        style.configure(
            "Title.TLabel",
            font=(self.ui_font, 30, "bold"),
            background="#f6f2ea",
        )
        style.configure(
            "Small.TLabel",
            font=(self.ui_font, 11),
            foreground="#665f55",
            background="#f6f2ea",
        )
        style.configure("TButton", font=(self.ui_font, 12), padding=(14, 9))
        style.configure("Accent.TButton", background="#1f5f56", foreground="#fffaf1")
        style.map("Accent.TButton", background=[("active", "#184d46")])

        root = ttk.Frame(self, padding=24)
        root.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(root)
        header.pack(fill=tk.X)
        ttk.Label(header, text="MLX Transcriber", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(header, text=app_subtitle(self.backend), style="Small.TLabel").pack(
            anchor=tk.W,
            pady=(4, 18),
        )

        body = ttk.Frame(root)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body, style="Panel.TFrame", padding=18)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        right = ttk.Frame(body, style="Panel.TFrame", padding=18)
        right.grid(row=0, column=1, sticky="nsew")

        ttk.Label(
            left,
            text="Audio queue",
            font=(self.ui_font, 16, "bold"),
            background="#fbf8f1",
        ).pack(anchor=tk.W)
        controls = ttk.Frame(left, style="Panel.TFrame")
        controls.pack(fill=tk.X, pady=(12, 10))
        ttk.Button(controls, text="Add files", command=self._add_files).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(controls, text="Add folder", command=self._add_folder).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(controls, text="Clear", command=self._clear_files).pack(side=tk.LEFT)

        self.file_list = tk.Listbox(
            left,
            bg="#fffdf7",
            fg="#23201c",
            selectbackground="#1f5f56",
            selectforeground="#fffaf1",
            activestyle="none",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#d8cfc1",
            font=(self.ui_font, 12),
        )
        self.file_list.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            right,
            text="Settings",
            font=(self.ui_font, 16, "bold"),
            background="#fbf8f1",
        ).pack(anchor=tk.W)
        self._field(right, "Output folder", self.output_dir, self._choose_output)
        self._combo(right, "Model preset", self.model_preset, [*labels, CUSTOM_PRESET_LABEL])
        self._field(right, "Custom model", self.custom_model, None)
        self._field(right, "Language", self.language, None)
        self._combo(right, "Task", self.task, ["transcribe", "translate"])
        if self.backend == FASTER_WHISPER_BACKEND:
            self._combo(right, "Device", self.device, ["auto", "cpu", "cuda"])

        checks = ttk.Frame(right, style="Panel.TFrame")
        checks.pack(fill=tk.X, pady=(12, 10))
        ttk.Checkbutton(checks, text="Search folders recursively", variable=self.recursive).pack(anchor=tk.W)
        ttk.Checkbutton(checks, text="Word timestamps in JSON", variable=self.word_timestamps).pack(anchor=tk.W)

        self.start_button = ttk.Button(
            right,
            text="Start transcription",
            style="Accent.TButton",
            command=self._start,
        )
        self.start_button.pack(fill=tk.X, pady=(8, 10))

        self.progress = ttk.Progressbar(right, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(0, 10))

        self.log = tk.Text(
            right,
            height=10,
            bg="#2c2924",
            fg="#f9f1df",
            insertbackground="#f9f1df",
            borderwidth=0,
            font=(self.mono_font, 11),
            wrap=tk.WORD,
        )
        self.log.pack(fill=tk.BOTH, expand=True)

    def _field(
        self,
        parent: ttk.Frame,
        label: str,
        var: tk.StringVar,
        command: Callable[[], None] | None,
    ) -> None:
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill=tk.X, pady=(12, 0))
        ttk.Label(frame, text=label, background="#fbf8f1").pack(anchor=tk.W)
        row = ttk.Frame(frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        entry = ttk.Entry(row, textvariable=var)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        if command:
            ttk.Button(row, text="Choose", command=command).pack(side=tk.LEFT, padx=(8, 0))

    def _combo(self, parent: ttk.Frame, label: str, var: tk.StringVar, values: list[str]) -> None:
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill=tk.X, pady=(12, 0))
        ttk.Label(frame, text=label, background="#fbf8f1").pack(anchor=tk.W)
        combo = ttk.Combobox(frame, textvariable=var, values=values, state="readonly")
        combo.pack(fill=tk.X, pady=(4, 0))

    def _add_files(self) -> None:
        patterns = " ".join(f"*{extension}" for extension in sorted(AUDIO_EXTENSIONS))
        names = filedialog.askopenfilenames(
            title="Select audio files",
            filetypes=[("Audio files", patterns), ("All files", "*.*")],
        )
        self._add_paths(Path(name) for name in names)

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select audio folder")
        if folder:
            self._add_paths([Path(folder)])

    def _choose_output(self) -> None:
        folder = filedialog.askdirectory(title="Select output folder")
        if folder:
            self.output_dir.set(folder)

    def _add_paths(self, paths) -> None:
        existing = set(self.selected_paths)
        for path in paths:
            resolved = path.expanduser().resolve()
            if resolved not in existing:
                self.selected_paths.append(resolved)
                existing.add(resolved)
                self.file_list.insert(tk.END, str(resolved))

    def _clear_files(self) -> None:
        self.selected_paths.clear()
        self.file_list.delete(0, tk.END)
        self.progress["value"] = 0

    def _resolved_model(self):
        label = self.model_preset.get()
        if label == CUSTOM_PRESET_LABEL:
            return resolve_model(backend=self.backend, explicit_model=self.custom_model.get())
        choice = choice_for_label(label, self.backend)
        return resolve_model(backend=self.backend, preset=choice.preset)

    def _start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        try:
            resolved = self._resolved_model()
            language = normalize_language(self.language.get())
        except TranscriberError as exc:
            messagebox.showerror("Cannot start", str(exc))
            return
        files = find_audio_files(self.selected_paths, recursive=self.recursive.get())
        if not files:
            messagebox.showerror("No audio files", "Add audio files or a folder with supported audio files.")
            return

        settings = {
            "output_dir": Path(self.output_dir.get()),
            "model": resolved.model_id,
            "compute_type": resolved.compute_type,
            "language": language,
            "task": self.task.get(),
            "word_timestamps": self.word_timestamps.get(),
            "device": self.device.get(),
        }
        self.start_button.configure(state=tk.DISABLED)
        self.progress.configure(maximum=len(files), value=0)
        self.log.delete("1.0", tk.END)
        self.worker = threading.Thread(target=self._run_jobs, args=(files, settings), daemon=True)
        self.worker.start()

    def _run_jobs(self, files: list[Path], settings: dict) -> None:
        try:
            engine = create_engine(self.backend)
        except TranscriberError as exc:
            self.events.put(("log", f"ERROR: {exc}\n\n"))
            self.events.put(("done", ""))
            return

        model_detail = settings["model"]
        if settings["compute_type"]:
            model_detail = f"{model_detail} ({settings['compute_type']})"
        self.events.put(("log", f"Backend: {engine.name}\nModel: {model_detail}\n"))
        if engine.name == FASTER_WHISPER_BACKEND:
            self.events.put(("log", f"Device: {settings['device']}\n"))

        for index, audio_path in enumerate(files, start=1):
            try:
                job = TranscriptionJob(
                    audio_path=audio_path,
                    output_dir=settings["output_dir"],
                    model=settings["model"],
                    language=settings["language"],
                    task=settings["task"],
                    word_timestamps=settings["word_timestamps"],
                    compute_type=settings["compute_type"],
                    device=settings["device"],
                )
                self.events.put(("log", f"[{index}/{len(files)}] {audio_path.name}\n"))
                output = transcribe(
                    job,
                    progress=lambda message: self.events.put(("log", message + "\n")),
                    engine=engine,
                )
                self.events.put(("log", f"Text: {output.text_path}\n\n"))
                self.events.put(("progress", str(index)))
            except Exception as exc:
                self.events.put(("log", f"ERROR: {audio_path.name}: {exc}\n\n"))
        self.events.put(("done", ""))

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.log.insert(tk.END, payload)
                    self.log.see(tk.END)
                elif kind == "progress":
                    self.progress["value"] = int(payload)
                elif kind == "done":
                    self.start_button.configure(state=tk.NORMAL)
                    self.log.insert(tk.END, "Finished.\n")
                    self.log.see(tk.END)
        except queue.Empty:
            pass
        self.after(100, self._drain_events)


def main() -> None:
    try:
        app = TranscriberApp()
    except TranscriberError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
    app.mainloop()


if __name__ == "__main__":
    main()
