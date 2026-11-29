from __future__ import annotations

import json
import queue
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

from whisper_train.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRAD_ACCUM,
    DEFAULT_LR,
    DEFAULT_VAL_RATIO,
    MODEL_ID,
    TrainPaths,
)
from whisper_train.export import export_to_ct2, merge_lora_adapter
from whisper_train.prepare import prepare_splits
from whisper_train.train_lora import TrainConfig, train_lora

from .config import DatasetPaths
from .display import format_duration
from .missing import find_missing_entries
from .state import DatasetState


# Recommended defaults for Sinhala SWE voice fine-tune on ~8GB GPU.
SWE_DEFAULT_EPOCHS = 3
SWE_DEFAULT_BATCH_SIZE = DEFAULT_BATCH_SIZE
SWE_DEFAULT_GRAD_ACCUM = DEFAULT_GRAD_ACCUM
SWE_DEFAULT_LR = DEFAULT_LR
SWE_DEFAULT_VAL_RATIO = DEFAULT_VAL_RATIO
SWE_DEFAULT_OUTPUT = Path("models/whisper-si-swe")

INDICATOR_IDLE = "#9e9e9e"
INDICATOR_RUNNING = "#fb8c00"
INDICATOR_SUCCESS = "#43a047"
INDICATOR_ERROR = "#e53935"
INDICATOR_OUTLINE = "#2e2e2e"


@dataclass
class DatasetTrainStats:
    total_entries: int
    valid_clips: int
    missing_clips: int
    total_duration_sec: float
    train_count: int | None
    val_count: int | None
    has_lora: bool
    has_merged: bool
    has_ct2: bool
    last_trained: str | None


class _QueueWriter:
    def __init__(self, output_queue: queue.Queue[str]) -> None:
        self._queue = output_queue

    def write(self, text: str) -> int:
        if text:
            self._queue.put(text)
        return len(text)

    def flush(self) -> None:
        return


def collect_train_stats(dataset_paths: DatasetPaths, output_dir: Path) -> DatasetTrainStats:
    state = DatasetState.load(dataset_paths)
    missing = find_missing_entries(state, dataset_paths)

    valid = 0
    for entry in state.entries:
        audio = dataset_paths.root / entry["audio_file"]
        transcript = entry.get("transcript", "").strip()
        if audio.is_file() and transcript:
            valid += 1

    train_count: int | None = None
    val_count: int | None = None
    train_json = dataset_paths.root / "splits" / "train.json"
    val_json = dataset_paths.root / "splits" / "val.json"
    if train_json.exists() and val_json.exists():
        train_count = len(json.loads(train_json.read_text(encoding="utf-8")))
        val_count = len(json.loads(val_json.read_text(encoding="utf-8")))

    lora_dir = output_dir / "lora_adapter"
    merged_dir = output_dir / "merged"
    ct2_dir = output_dir / "ct2"

    last_trained = None
    for candidate in (ct2_dir, merged_dir, lora_dir):
        if candidate.exists():
            mtime = datetime.fromtimestamp(candidate.stat().st_mtime)
            stamp = mtime.strftime("%Y-%m-%d %H:%M")
            if last_trained is None or stamp > last_trained:
                last_trained = stamp

    return DatasetTrainStats(
        total_entries=len(state.entries),
        valid_clips=valid,
        missing_clips=len(missing),
        total_duration_sec=state.total_duration_sec,
        train_count=train_count,
        val_count=val_count,
        has_lora=lora_dir.exists(),
        has_merged=merged_dir.exists(),
        has_ct2=ct2_dir.exists(),
        last_trained=last_trained,
    )


class TrainTab(ttk.Frame):
    def __init__(
        self,
        master: ttk.Notebook,
        dataset_paths: DatasetPaths,
        body_font: tuple[str, int, str],
        title_font: tuple[str, int, str],
        status_font: tuple[str, int, str],
        is_busy: Callable[[], bool],
        set_busy: Callable[[bool], None],
    ) -> None:
        super().__init__(master, padding=0)
        self.dataset_paths = dataset_paths
        self.output_dir = (dataset_paths.root.parent / SWE_DEFAULT_OUTPUT).resolve()

        self.body_font = body_font
        self.title_font = title_font
        self.status_font = status_font
        self._is_busy = is_busy
        self._set_busy = set_busy

        self._running = False
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._poll_log_job: str | None = None

        self._build_ui()
        self.refresh_stats()

    def _build_ui(self) -> None:
        pad = {"padx": 12, "pady": 6}

        top = ttk.Frame(self)
        top.pack(fill="x", **pad)

        ttk.Label(
            top,
            text="Whisper SWE Fine-tune",
            font=self.title_font,
        ).pack(side="left", anchor="w")

        indicator_frame = ttk.Frame(top)
        indicator_frame.pack(side="right", anchor="e")
        self.status_label = ttk.Label(indicator_frame, text="Idle", font=self.status_font)
        self.status_label.pack(side="right", padx=(0, 8))
        self.indicator_canvas = tk.Canvas(
            indicator_frame,
            width=26,
            height=26,
            highlightthickness=0,
            borderwidth=0,
        )
        self.indicator_canvas.pack(side="right")
        self._indicator_circle = self.indicator_canvas.create_oval(
            3, 3, 23, 23, fill=INDICATOR_IDLE, outline=INDICATOR_OUTLINE, width=1
        )

        hero = ttk.LabelFrame(self, text="One-Click SWE Fine-tune", padding=12)
        hero.pack(fill="x", padx=12, pady=(0, 8))

        ttk.Label(
            hero,
            text=(
                "Runs prepare → LoRA train → merge → CT2 export with RTX 3050-friendly defaults."
            ),
            font=self.body_font,
            wraplength=700,
        ).pack(anchor="w", pady=(0, 8))

        self.one_click_btn = ttk.Button(
            hero,
            text="Fine-tune SWE (default settings)",
            command=self.on_one_click_finetune,
        )
        self.one_click_btn.pack(anchor="w")

        self.defaults_var = tk.StringVar()
        ttk.Label(hero, textvariable=self.defaults_var, font=self.status_font).pack(
            anchor="w", pady=(8, 0)
        )
        self._update_defaults_label()

        stats_frame = ttk.LabelFrame(self, text="Dataset & Model Status", padding=12)
        stats_frame.pack(fill="x", padx=12, pady=8)

        self.stats_var = tk.StringVar(value="Loading...")
        ttk.Label(stats_frame, textvariable=self.stats_var, font=self.body_font, justify="left").pack(
            anchor="w"
        )

        ttk.Button(stats_frame, text="Refresh Status", command=self.refresh_stats).pack(
            anchor="w", pady=(8, 0)
        )

        steps = ttk.LabelFrame(self, text="Manual Steps", padding=12)
        steps.pack(fill="x", padx=12, pady=8)

        row = ttk.Frame(steps)
        row.pack(fill="x")

        self.prepare_btn = ttk.Button(row, text="Prepare Splits", command=self.on_prepare)
        self.prepare_btn.pack(side="left", padx=(0, 8))

        self.train_btn = ttk.Button(row, text="Train LoRA", command=self.on_train)
        self.train_btn.pack(side="left", padx=(0, 8))

        self.merge_btn = ttk.Button(row, text="Merge Model", command=self.on_merge)
        self.merge_btn.pack(side="left", padx=(0, 8))

        self.export_btn = ttk.Button(row, text="Export CT2", command=self.on_export_ct2)
        self.export_btn.pack(side="left", padx=(0, 8))

        self.validate_btn = ttk.Button(row, text="Validate Model", command=self.on_validate)
        self.validate_btn.pack(side="left")

        log_frame = ttk.LabelFrame(self, text="Training Log", padding=8)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=12,
            wrap="word",
            font=("Consolas", 10),
            state="disabled",
        )
        self.log_text.pack(fill="both", expand=True)

    def _update_defaults_label(self) -> None:
        self.defaults_var.set(
            f"Model: {MODEL_ID} | epochs={SWE_DEFAULT_EPOCHS} | batch={SWE_DEFAULT_BATCH_SIZE} | "
            f"grad_accum={SWE_DEFAULT_GRAD_ACCUM} | lr={SWE_DEFAULT_LR:g} | val_ratio={SWE_DEFAULT_VAL_RATIO}"
        )

    def _train_paths(self) -> TrainPaths:
        return TrainPaths(
            dataset_dir=self.dataset_paths.root.resolve(),
            output_dir=self.output_dir,
        )

    def _set_indicator(self, state: str) -> None:
        colors = {
            "idle": INDICATOR_IDLE,
            "running": INDICATOR_RUNNING,
            "success": INDICATOR_SUCCESS,
            "error": INDICATOR_ERROR,
        }
        labels = {
            "idle": "Idle",
            "running": "Running",
            "success": "Done",
            "error": "Error",
        }
        self.indicator_canvas.itemconfigure(
            self._indicator_circle, fill=colors.get(state, INDICATOR_IDLE)
        )
        self.status_label.configure(text=labels.get(state, "Idle"))

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    @property
    def is_running(self) -> bool:
        return self._running

    def _set_buttons_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for btn in (
            self.one_click_btn,
            self.prepare_btn,
            self.train_btn,
            self.merge_btn,
            self.export_btn,
            self.validate_btn,
        ):
            btn.configure(state=state)

    def refresh_stats(self) -> None:
        stats = collect_train_stats(self.dataset_paths, self.output_dir)
        splits = (
            f"train {stats.train_count} | val {stats.val_count}"
            if stats.train_count is not None
            else "not prepared"
        )
        model_bits = []
        if stats.has_lora:
            model_bits.append("LoRA")
        if stats.has_merged:
            model_bits.append("merged")
        if stats.has_ct2:
            model_bits.append("CT2")
        model_status = ", ".join(model_bits) if model_bits else "not trained yet"
        trained = stats.last_trained or "never"

        self.stats_var.set(
            "\n".join(
                [
                    f"Dataset: {stats.valid_clips} valid clips | "
                    f"{format_duration(stats.total_duration_sec)} audio",
                    f"Entries: {stats.total_entries} total | missing audio: {stats.missing_clips}",
                    f"Splits: {splits}",
                    f"Model: {model_status} | last update: {trained}",
                    f"Output: {self.output_dir}",
                ]
            )
        )

    def _start_log_polling(self) -> None:
        if self._poll_log_job is None:
            self._poll_log_job = self.after(100, self._poll_log)

    def _poll_log(self) -> None:
        while True:
            try:
                chunk = self._log_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(chunk)
        self._poll_log_job = self.after(100, self._poll_log)

    def _stop_log_polling(self) -> None:
        if self._poll_log_job is not None:
            self.after_cancel(self._poll_log_job)
            self._poll_log_job = None

    def _run_task(self, title: str, work) -> None:
        if self._running or self._is_busy():
            messagebox.showwarning("Fine-tune", "Another task is already running.")
            return

        self._running = True
        self._set_busy(True)
        self._set_buttons_enabled(False)
        self._set_indicator("running")
        self._append_log(f"\n=== {title} ===\n")
        self._start_log_polling()

        def done(result: tuple[bool, str | None]) -> None:
            success, error = result
            self._running = False
            self._set_busy(False)
            self._set_buttons_enabled(True)
            self._stop_log_polling()
            while True:
                try:
                    chunk = self._log_queue.get_nowait()
                    self._append_log(chunk)
                except queue.Empty:
                    break
            self.refresh_stats()
            if success:
                self._set_indicator("success")
                self._append_log(f"\n=== {title} complete ===\n")
            else:
                self._set_indicator("error")
                self._append_log(f"\nERROR: {error}\n")
                messagebox.showerror(title, error or "Unknown error")

        def runner() -> None:
            success, error = False, None
            writer = _QueueWriter(self._log_queue)
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = writer
            sys.stderr = writer
            try:
                work()
                success = True
            except Exception as exc:  # noqa: BLE001 - show in UI
                error = str(exc)
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
            self.after(0, lambda: done((success, error)))

        threading.Thread(target=runner, daemon=True).start()

    def on_one_click_finetune(self) -> None:
        stats = collect_train_stats(self.dataset_paths, self.output_dir)
        if stats.valid_clips < 5:
            messagebox.showerror(
                "Fine-tune",
                f"Need at least 5 valid clips, found {stats.valid_clips}. Record more audio first.",
            )
            return
        if stats.missing_clips:
            if not messagebox.askyesno(
                "Missing Audio",
                f"{stats.missing_clips} clip(s) are missing audio files.\n"
                "Continue fine-tune without them?",
            ):
                return

        if stats.has_ct2 and not messagebox.askyesno(
            "Replace Model",
            "This will retrain from scratch and replace the existing model. Continue?",
        ):
            return

        def work() -> None:
            paths = self._train_paths()
            counts = prepare_splits(paths, val_ratio=SWE_DEFAULT_VAL_RATIO)
            print(f"Splits: {counts}")
            train_lora(
                paths,
                TrainConfig(
                    epochs=SWE_DEFAULT_EPOCHS,
                    batch_size=SWE_DEFAULT_BATCH_SIZE,
                    grad_accum=SWE_DEFAULT_GRAD_ACCUM,
                    learning_rate=SWE_DEFAULT_LR,
                ),
            )
            merge_lora_adapter(paths.output_dir / "lora_adapter", paths.output_dir / "merged")
            export_to_ct2(paths.output_dir / "merged", paths.output_dir / "ct2")
            print("\nDone! Fast inference model:")
            print(f"  {paths.output_dir / 'ct2'}")

        self._run_task("SWE Fine-tune Pipeline", work)

    def on_prepare(self) -> None:
        def work() -> None:
            counts = prepare_splits(self._train_paths(), val_ratio=SWE_DEFAULT_VAL_RATIO)
            print(f"Prepared splits: {counts}")

        self._run_task("Prepare Splits", work)

    def on_train(self) -> None:
        def work() -> None:
            train_lora(
                self._train_paths(),
                TrainConfig(
                    epochs=SWE_DEFAULT_EPOCHS,
                    batch_size=SWE_DEFAULT_BATCH_SIZE,
                    grad_accum=SWE_DEFAULT_GRAD_ACCUM,
                    learning_rate=SWE_DEFAULT_LR,
                ),
            )

        self._run_task("Train LoRA", work)

    def on_merge(self) -> None:
        def work() -> None:
            paths = self._train_paths()
            merge_lora_adapter(paths.output_dir / "lora_adapter", paths.output_dir / "merged")

        self._run_task("Merge Model", work)

    def on_export_ct2(self) -> None:
        def work() -> None:
            paths = self._train_paths()
            export_to_ct2(paths.output_dir / "merged", paths.output_dir / "ct2")

        self._run_task("Export CT2", work)

    def on_validate(self) -> None:
        merged = self.output_dir / "merged"
        if not merged.exists():
            messagebox.showerror("Validate", "Merged model not found. Run fine-tune first.")
            return

        def work() -> None:
            root = self.dataset_paths.root.parent
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from scripts.validate_model import main as validate_main

            validate_main()

        self._run_task("Validate Model", work)
