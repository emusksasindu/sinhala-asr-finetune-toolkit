"""GUI tab: live and batch transcription with fine-tuned CT2."""
from __future__ import annotations

import threading
import tkinter as tk
import uuid
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

from .config import SAMPLE_RATE
from .live_transcribe import (
    DEFAULT_CHUNK_SEC,
    MAX_CHUNK_SEC,
    MIN_CHUNK_SEC,
    Ct2TranscriberSession,
    LiveAudioCapture,
    TranscriptChunk,
    TranscriptionWorker,
    chunk_audio,
    cleanup_transcribe_temp_wavs,
    resolve_ct2_dir,
    transcribe_temp_dir,
)

INDICATOR_IDLE = "#9e9e9e"
INDICATOR_LISTENING = "#e53935"
INDICATOR_PROCESSING = "#fb8c00"
INDICATOR_OUTLINE = "#2e2e2e"


def _format_time(seconds: float) -> str:
    whole = int(max(0, seconds))
    minutes, secs = divmod(whole, 60)
    return f"{minutes:02d}:{secs:02d}"


class LiveTranscribeTab:
    def __init__(
        self,
        notebook: ttk.Notebook,
        dataset_root: Path,
        *,
        sinhala_font: tuple[str, int, str],
        body_font: tuple[str, int, str],
        status_font: tuple[str, int, str],
        set_global_busy: Callable[[bool], None],
    ) -> None:
        self.dataset_root = dataset_root
        self.ct2_dir = resolve_ct2_dir(dataset_root)
        self.sinhala_font = sinhala_font
        self.body_font = body_font
        self.status_font = status_font
        self._set_global_busy = set_global_busy

        self.frame = ttk.Frame(notebook)
        self._running = False
        self._loading_model = False
        self._transcriber: Ct2TranscriberSession | None = None
        self._worker: TranscriptionWorker | None = None
        self._capture: LiveAudioCapture | None = None
        self._live_tick_id: str | None = None
        self._chunk_index = 0
        self._pending_jobs = 0
        self._session_mode = "live"
        self._session_id = ""
        self._temp_dir = transcribe_temp_dir(dataset_root)
        self._mode = tk.StringVar(value="live")
        self._chunk_sec = tk.DoubleVar(value=DEFAULT_CHUNK_SEC)

        cleanup_transcribe_temp_wavs(dataset_root)
        self._build_ui()

    def _build_ui(self) -> None:
        pad = {"padx": 12, "pady": 6}

        top = ttk.Frame(self.frame)
        top.pack(fill="x", **pad)

        ttk.Label(
            top,
            text="CT2 Fast Turbo — Live Transcription",
            font=self.body_font,
        ).pack(side="left", anchor="w")

        indicator_frame = ttk.Frame(top)
        indicator_frame.pack(side="right")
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

        model_line = (
            f"Model: {self.ct2_dir}"
            if self.ct2_dir.exists()
            else f"Model missing: {self.ct2_dir} — run Fine-tune pipeline first"
        )
        self.model_var = tk.StringVar(value=model_line)
        ttk.Label(self.frame, textvariable=self.model_var, font=self.status_font).pack(
            anchor="w", **pad
        )

        mode_frame = ttk.LabelFrame(self.frame, text="Mode", padding=10)
        mode_frame.pack(fill="x", padx=12, pady=(0, 8))

        self.live_mode_btn = ttk.Radiobutton(
            mode_frame,
            text="Live — chunk and transcribe while you speak",
            variable=self._mode,
            value="live",
        )
        self.live_mode_btn.pack(anchor="w")
        self.record_mode_btn = ttk.Radiobutton(
            mode_frame,
            text="Record — speak freely, transcribe all chunks after you stop",
            variable=self._mode,
            value="record",
        )
        self.record_mode_btn.pack(anchor="w", pady=(4, 0))

        settings = ttk.Frame(mode_frame)
        settings.pack(fill="x", pady=(8, 0))
        ttk.Label(settings, text="Chunk size (sec):", font=self.status_font).pack(side="left")
        self.chunk_spin = ttk.Spinbox(
            settings,
            from_=MIN_CHUNK_SEC,
            to=MAX_CHUNK_SEC,
            increment=1.0,
            textvariable=self._chunk_sec,
            width=6,
        )
        self.chunk_spin.pack(side="left", padx=(6, 0))
        ttk.Label(
            settings,
            text="(8–15s matches training clips; max 30s for Whisper)",
            font=self.status_font,
        ).pack(side="left", padx=(8, 0))

        ttk.Label(
            mode_frame,
            text=(
                "Speak like the Record tab prompts: English tech terms + simple spoken Sinhala "
                "(කරලා, බලන්න, නිසා, එක). Formal/book Sinhala often transcribes badly until "
                "you record more casual examples and retrain."
            ),
            font=self.status_font,
            wraplength=720,
        ).pack(anchor="w", pady=(8, 0))

        btn_row = ttk.Frame(self.frame)
        btn_row.pack(fill="x", padx=12, pady=4)

        self.start_btn = ttk.Button(
            btn_row,
            text="Start Listening",
            command=self.on_start_stop,
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        self.clear_btn = ttk.Button(btn_row, text="Clear Output", command=self.on_clear)
        self.clear_btn.pack(side="left")

        out_frame = ttk.LabelFrame(self.frame, text="Transcription output", padding=8)
        out_frame.pack(fill="both", expand=True, padx=12, pady=8)

        self.output_text = scrolledtext.ScrolledText(
            out_frame,
            height=16,
            wrap="word",
            font=self.sinhala_font,
        )
        self.output_text.pack(fill="both", expand=True)

        self.status_var = tk.StringVar(value="Choose Live or Record, then press Start Listening.")
        ttk.Label(self.frame, textvariable=self.status_var, font=self.status_font).pack(
            anchor="w", padx=12, pady=(0, 12)
        )

    @property
    def is_running(self) -> bool:
        return self._running or self._loading_model

    def _set_indicator(self, color: str) -> None:
        self.indicator_canvas.itemconfigure(self._indicator_circle, fill=color)

    def _set_status(self, message: str) -> None:
        self.status_var.set(message)

    def _append_output(self, line: str) -> None:
        self.output_text.insert("end", line + "\n")
        self.output_text.see("end")

    def _read_chunk_sec(self) -> float:
        try:
            value = float(self._chunk_sec.get())
        except (tk.TclError, ValueError):
            value = DEFAULT_CHUNK_SEC
        return max(MIN_CHUNK_SEC, min(MAX_CHUNK_SEC, value))

    def on_clear(self) -> None:
        if self._running:
            return
        self.output_text.delete("1.0", "end")

    def on_start_stop(self) -> None:
        if self._loading_model:
            return
        if self._running:
            self._stop_session()
            return
        if not self.ct2_dir.exists():
            messagebox.showerror(
                "CT2 Model",
                f"CT2 model not found at:\n{self.ct2_dir}\n\nRun the Fine-tune pipeline first.",
            )
            return
        self._loading_model = True
        self._set_global_busy(True)
        self._apply_loading_controls()
        self._set_indicator(INDICATOR_PROCESSING)
        self._set_status("Loading CT2 model...")

        def load() -> Ct2TranscriberSession:
            return Ct2TranscriberSession(self.ct2_dir)

        def done(transcriber: Ct2TranscriberSession | None, error: Exception | None) -> None:
            self._loading_model = False
            if error:
                self._set_global_busy(False)
                self._apply_idle_controls()
                self._set_indicator(INDICATOR_IDLE)
                self._set_status(f"Failed to load model: {error}")
                messagebox.showerror("CT2 Model", str(error))
                return
            self._begin_session(transcriber)

        threading.Thread(
            target=lambda: self._finish_load(load(), done),
            daemon=True,
        ).start()

    def _finish_load(
        self,
        transcriber: Ct2TranscriberSession,
        done: Callable[[Ct2TranscriberSession | None, Exception | None], None],
    ) -> None:
        try:
            done(transcriber, None)
        except Exception as exc:  # noqa: BLE001
            done(None, exc)

    def _begin_session(self, transcriber: Ct2TranscriberSession) -> None:
        cleanup_transcribe_temp_wavs(self.dataset_root)
        self._session_id = uuid.uuid4().hex[:8]
        self._transcriber = transcriber
        self._worker = TranscriptionWorker(
            transcriber,
            self._temp_dir,
            self._session_id,
        )
        self._worker.on_result = self._on_chunk_result
        self._worker.on_error = self._on_chunk_error

        self._capture = LiveAudioCapture()
        self._capture.start()
        self._running = True
        self._chunk_index = 0
        self._pending_jobs = 0

        mode = self._mode.get()
        self._session_mode = mode
        self._apply_running_controls()
        self._set_indicator(INDICATOR_LISTENING)
        if mode == "live":
            self._set_status("Live mode — speaking will be chunked and transcribed on the fly.")
            self._schedule_live_tick()
        else:
            self._set_status("Record mode — speak as long as you want, then press Stop.")

        self._set_global_busy(True)

    def _schedule_live_tick(self) -> None:
        if not self._running or self._session_mode != "live":
            return
        self._live_tick()
        self._live_tick_id = self.frame.after(400, self._schedule_live_tick)

    def _live_tick(self) -> None:
        if not self._running or not self._capture or not self._worker:
            return
        chunk_sec = self._read_chunk_sec()
        chunk_samples = int(chunk_sec * SAMPLE_RATE)
        pending = self._capture.unprocessed_audio()
        while len(pending) >= chunk_samples:
            piece = pending[:chunk_samples]
            start_sec = self._capture.processed_seconds
            end_sec = start_sec + chunk_sec
            self._capture.consume_samples(chunk_samples)
            self._submit_chunk(piece, start_sec, end_sec)
            pending = self._capture.unprocessed_audio()

    def _submit_chunk(self, audio, start_sec: float, end_sec: float) -> None:
        if not self._worker:
            return
        self._pending_jobs += 1
        self._set_indicator(INDICATOR_PROCESSING)
        self._set_status(f"Transcribing chunk {self._chunk_index + 1}...")
        index = self._chunk_index
        self._chunk_index += 1
        self._worker.submit(audio.copy(), index, start_sec, end_sec)

    def _on_chunk_result(self, chunk: TranscriptChunk) -> None:
        self.frame.after(0, lambda: self._handle_chunk_result(chunk))

    def _on_chunk_error(
        self,
        error: Exception,
        index: int,
        start_sec: float,
        end_sec: float,
    ) -> None:
        self.frame.after(
            0,
            lambda: self._handle_chunk_error(error, index, start_sec, end_sec),
        )

    def _handle_chunk_result(self, chunk: TranscriptChunk) -> None:
        self._pending_jobs = max(0, self._pending_jobs - 1)
        label = f"[{_format_time(chunk.start_sec)}–{_format_time(chunk.end_sec)}]"
        text = chunk.text.strip() if chunk.text else "(no speech detected)"
        self._append_output(f"{label} {text}")
        if self._running:
            if self._pending_jobs:
                self._set_status(f"Transcribing... ({self._pending_jobs} chunk(s) in queue)")
                self._set_indicator(INDICATOR_PROCESSING)
            else:
                self._set_indicator(INDICATOR_LISTENING)
                mode = "Live" if self._session_mode == "live" else "Record"
                self._set_status(f"{mode} mode — listening...")
        elif self._pending_jobs == 0:
            self._finalize_session()

    def _handle_chunk_error(
        self,
        error: Exception,
        index: int,
        start_sec: float,
        end_sec: float,
    ) -> None:
        self._pending_jobs = max(0, self._pending_jobs - 1)
        self._append_output(
            f"[{_format_time(start_sec)}–{_format_time(end_sec)}] ERROR: {error}"
        )
        if self._running and not self._pending_jobs:
            self._set_indicator(INDICATOR_LISTENING)
        elif not self._running and self._pending_jobs == 0:
            self._finalize_session()

    def _stop_session(self) -> None:
        if self._live_tick_id:
            self.frame.after_cancel(self._live_tick_id)
            self._live_tick_id = None

        capture = self._capture
        self._capture = None
        self._running = False

        audio = capture.buffer_audio() if capture else None
        if capture:
            capture.stop()

        self._apply_processing_controls()
        self._set_indicator(INDICATOR_PROCESSING)
        self._set_status("Processing remaining audio...")

        mode = self._session_mode
        chunk_sec = self._read_chunk_sec()

        if mode == "record" and audio is not None and audio.size:
            chunks = chunk_audio(audio, SAMPLE_RATE, chunk_sec)
            for index, piece in enumerate(chunks):
                start_sec = index * chunk_sec
                end_sec = start_sec + (len(piece) / SAMPLE_RATE)
                self._submit_chunk(piece, start_sec, end_sec)
        elif mode == "live" and capture and audio is not None:
            tail = capture.unprocessed_audio()
            min_samples = int(MIN_CHUNK_SEC * SAMPLE_RATE)
            if len(tail) >= min_samples:
                start_sec = capture.processed_seconds
                end_sec = start_sec + (len(tail) / SAMPLE_RATE)
                self._submit_chunk(tail, start_sec, end_sec)
                capture.consume_samples(len(tail))

        if self._pending_jobs == 0:
            self._finalize_session()
        else:
            self._set_status(f"Finishing {self._pending_jobs} chunk(s)...")

    def _finalize_session(self) -> None:
        if self._worker:
            self._worker.close()
            self._worker = None
        self._transcriber = None
        removed = cleanup_transcribe_temp_wavs(self.dataset_root)
        self._set_global_busy(False)
        self._apply_idle_controls()
        self._set_indicator(INDICATOR_IDLE)
        if not self._pending_jobs:
            suffix = f" ({removed} temp file(s) cleaned)" if removed else ""
            self._set_status(f"Stopped. Press Start Listening to try again.{suffix}")

    def _apply_idle_controls(self) -> None:
        self.start_btn.configure(text="Start Listening", state="normal")
        self.clear_btn.configure(state="normal")
        self.live_mode_btn.configure(state="normal")
        self.record_mode_btn.configure(state="normal")
        self.chunk_spin.configure(state="normal")

    def _apply_loading_controls(self) -> None:
        self.start_btn.configure(text="Start Listening", state="disabled")
        self.clear_btn.configure(state="disabled")
        self.live_mode_btn.configure(state="disabled")
        self.record_mode_btn.configure(state="disabled")
        self.chunk_spin.configure(state="disabled")

    def _apply_running_controls(self) -> None:
        self.start_btn.configure(text="Stop", state="normal")
        self.clear_btn.configure(state="disabled")
        self.live_mode_btn.configure(state="disabled")
        self.record_mode_btn.configure(state="disabled")
        self.chunk_spin.configure(state="disabled")

    def _apply_processing_controls(self) -> None:
        self.start_btn.configure(text="Processing...", state="disabled")
        self.clear_btn.configure(state="disabled")
        self.live_mode_btn.configure(state="disabled")
        self.record_mode_btn.configure(state="disabled")
        self.chunk_spin.configure(state="disabled")

    def stop_if_running(self) -> None:
        if self._running:
            self._stop_session()
        if self._worker:
            self._worker.close()
            self._worker = None
        cleanup_transcribe_temp_wavs(self.dataset_root)
