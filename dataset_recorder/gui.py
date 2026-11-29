from __future__ import annotations

import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import messagebox, ttk

from .audio import AudioRecorder, save_wav, validate_recording
from .config import SENTENCE_QUEUE_REFILL_AT, DatasetPaths
from .generation_settings import GenerationSettings
from .display import format_duration, progress_bar
from .missing import (
    commit_missing_replacement,
    find_missing_entries,
    pending_from_entry,
)
from .record import _commit_recording, _ensure_pending_sentence
from .sentences import (
    _normalize_sentence_pair,
    _sentence_word_count,
    pop_next_sentence,
    refill_sentence_queue,
)
from .state import DatasetState, PendingSentence, utc_now
from .train_tab import TrainTab


SINHALA_FONT_CANDIDATES = (
    "Iskoola Pota",
    "Nirmala UI",
    "Noto Sans Sinhala",
    "Arial Unicode MS",
    "Segoe UI",
)

INDICATOR_READY = "#43a047"
INDICATOR_RECORDING = "#e53935"
INDICATOR_OUTLINE = "#2e2e2e"


def _pick_font(root: tk.Tk, size: int, weight: str = "normal") -> tuple[str, int, str]:
    available = set(tkfont.families(root))
    for name in SINHALA_FONT_CANDIDATES:
        if name in available:
            return (name, size, weight)
    return ("TkDefaultFont", size, weight)


def _write_prompt_file(paths: DatasetPaths, sinhala: str, english: str) -> None:
    paths.current_sentence.write_text(
        "සිංහල (කියවන්න):\n"
        f"{sinhala}\n\n"
        "English:\n"
        f"{english}\n",
        encoding="utf-8-sig",
    )


class RecorderGuiApp:
    def __init__(self, paths: DatasetPaths, prefer_agent: bool = True) -> None:
        self.paths = paths
        self.prefer_agent = prefer_agent
        self.state = DatasetState.load(paths)
        self.state.begin_session()
        self.state.save(paths)

        self.recorder: AudioRecorder | None = None
        self.recording = False
        self.busy = False
        self.pending: PendingSentence | None = None
        self.replace_entry: dict | None = None
        self.replace_queue: list[dict] = []

        self.root = tk.Tk()
        self.root.title("Sinhala SWE Voice Dataset & Fine-tune")
        self.root.geometry("860x820")
        self.root.minsize(720, 620)

        self.title_font = _pick_font(self.root, 14, "bold")
        self.body_font = _pick_font(self.root, 13)
        self.sinhala_font = _pick_font(self.root, 18)
        self.status_font = _pick_font(self.root, 11)

        self._build_ui()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.on_quit)

        self._set_status("Preparing sentence queue...")
        self._run_background(self._prepare_startup, self._on_startup_ready)

    def _is_global_busy(self) -> bool:
        return self.busy or self.recording or self.train_tab.is_running or self.live_tab.is_running

    def _set_global_busy(self, value: bool) -> None:
        self.busy = value
        if value:
            self._set_buttons_enabled(False)
        elif not self.recording and not self.train_tab.is_running:
            self._set_buttons_enabled(True)

    def _build_ui(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True)

        self.record_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.record_tab, text="Record")
        self._build_record_tab(self.record_tab)

        self.train_tab = TrainTab(
            self.notebook,
            self.paths,
            body_font=self.body_font,
            title_font=self.title_font,
            status_font=self.status_font,
            is_busy=self._is_global_busy,
            set_busy=self._set_global_busy,
        )
        self.notebook.add(self.train_tab, text="Fine-tune")

        from .live_transcribe_tab import LiveTranscribeTab

        self.live_tab = LiveTranscribeTab(
            self.notebook,
            self.paths.root,
            sinhala_font=self.sinhala_font,
            body_font=self.body_font,
            status_font=self.status_font,
            set_global_busy=self._set_global_busy,
        )
        self.notebook.add(self.live_tab.frame, text="Transcribe")

    def _build_record_tab(self, parent: ttk.Frame) -> None:
        pad = {"padx": 12, "pady": 6}

        top_bar = ttk.Frame(parent)
        top_bar.pack(fill="x", **pad)

        header = ttk.Label(
            top_bar,
            text="Sinhala Software-Engineering Voice Dataset Recorder",
            font=self.title_font,
        )
        header.pack(side="left", anchor="w")

        indicator_frame = ttk.Frame(top_bar)
        indicator_frame.pack(side="right", anchor="e")

        self.indicator_canvas = tk.Canvas(
            indicator_frame,
            width=26,
            height=26,
            highlightthickness=0,
            borderwidth=0,
        )
        self.indicator_canvas.pack(side="right")
        self._indicator_circle = self.indicator_canvas.create_oval(
            3, 3, 23, 23, fill=INDICATOR_READY, outline=INDICATOR_OUTLINE, width=1
        )

        self.progress_var = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.progress_var, font=self.body_font).pack(
            anchor="w", **pad
        )

        self._build_generation_settings_panel(parent, pad)

        frame = ttk.LabelFrame(parent, text="Sentence", padding=12)
        frame.pack(fill="both", expand=True, padx=12, pady=8)

        ttk.Label(frame, text="සිංහල:", font=self.body_font).pack(anchor="w")
        self.sinhala_text = tk.Text(frame, height=4, wrap="word", font=self.sinhala_font)
        self.sinhala_text.pack(fill="both", expand=True, pady=(4, 10))
        self.sinhala_text.configure(state="disabled")

        ttk.Label(frame, text="English:", font=self.body_font).pack(anchor="w")
        self.english_text = tk.Text(frame, height=3, wrap="word", font=self.body_font)
        self.english_text.pack(fill="both", expand=True, pady=(4, 0))
        self.english_text.configure(state="disabled")

        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill="x", padx=12, pady=8)

        self.record_btn = ttk.Button(
            btn_frame,
            text="Start Recording  (Enter)",
            command=self.on_record_toggle,
        )
        self.record_btn.pack(side="left", padx=(0, 8))

        self.skip_btn = ttk.Button(btn_frame, text="Skip  (s)", command=self.on_skip)
        self.skip_btn.pack(side="left", padx=(0, 8))

        self.quit_btn = ttk.Button(btn_frame, text="Quit & Save  (q)", command=self.on_quit)
        self.quit_btn.pack(side="left", padx=(0, 8))

        self.missing_btn = ttk.Button(
            btn_frame,
            text="Find Missing & Replace",
            command=self.on_find_missing,
        )
        self.missing_btn.pack(side="left")

        self.suggest_btn = ttk.Button(
            btn_frame,
            text="Suggest New Text",
            command=self.on_suggest_new_text,
        )
        self.suggest_btn.pack(side="left", padx=(8, 0))
        self.suggest_btn.pack_forget()

        self.status_var = tk.StringVar(value="Loading...")
        ttk.Label(parent, textvariable=self.status_var, font=self.status_font).pack(
            anchor="w", padx=12, pady=(0, 12)
        )

        self._update_progress()

    def _build_generation_settings_panel(self, parent: ttk.Frame, pad: dict) -> None:
        settings = self.state.generation_settings
        panel = ttk.LabelFrame(parent, text="Sentence Generation Settings", padding=10)
        panel.pack(fill="x", padx=12, pady=(0, 8))

        row1 = ttk.Frame(panel)
        row1.pack(fill="x", pady=(0, 6))

        ttk.Label(row1, text="Min words:", font=self.status_font).pack(side="left")
        self.min_words_var = tk.StringVar(value=str(settings.min_words))
        ttk.Entry(row1, textvariable=self.min_words_var, width=5).pack(
            side="left", padx=(4, 12)
        )

        ttk.Label(row1, text="Max words:", font=self.status_font).pack(side="left")
        self.max_words_var = tk.StringVar(value=str(settings.max_words))
        ttk.Entry(row1, textvariable=self.max_words_var, width=5).pack(
            side="left", padx=(4, 12)
        )

        ttk.Label(row1, text="Target spoken (sec):", font=self.status_font).pack(side="left")
        self.target_sec_var = tk.StringVar(value=settings.target_spoken_sec)
        ttk.Entry(row1, textvariable=self.target_sec_var, width=8).pack(
            side="left", padx=(4, 0)
        )

        row2 = ttk.Frame(panel)
        row2.pack(fill="x", pady=(0, 6))

        ttk.Label(row2, text="Queue batch:", font=self.status_font).pack(side="left")
        self.agent_batch_var = tk.StringVar(value=str(settings.agent_batch_size))
        ttk.Entry(row2, textvariable=self.agent_batch_var, width=5).pack(
            side="left", padx=(4, 12)
        )

        ttk.Label(row2, text="Agent request count:", font=self.status_font).pack(side="left")
        self.agent_request_var = tk.StringVar(value=str(settings.agent_request_size))
        ttk.Entry(row2, textvariable=self.agent_request_var, width=5).pack(
            side="left", padx=(4, 12)
        )

        ttk.Button(row2, text="Save Settings", command=self.on_save_generation_settings).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(
            row2,
            text="Refill Queue Now",
            command=self.on_refill_queue_now,
        ).pack(side="left")

        self.settings_summary_var = tk.StringVar(value=self._generation_settings_summary())
        ttk.Label(panel, textvariable=self.settings_summary_var, font=self.status_font).pack(
            anchor="w"
        )

    def _generation_settings_summary(self) -> str:
        settings = self.state.generation_settings
        queued = len(self.state.sentence_queue)
        return (
            f"{settings.summary()} | "
            f"Queued now: {queued} | refill when below {SENTENCE_QUEUE_REFILL_AT}"
        )

    def _read_generation_settings_from_form(self) -> GenerationSettings:
        return GenerationSettings(
            min_words=int(self.min_words_var.get().strip()),
            max_words=int(self.max_words_var.get().strip()),
            target_spoken_sec=self.target_sec_var.get().strip(),
            agent_batch_size=int(self.agent_batch_var.get().strip()),
            agent_request_size=int(self.agent_request_var.get().strip()),
        )

    def on_save_generation_settings(self) -> None:
        if self.busy or self.recording or self.train_tab.is_running:
            return
        try:
            settings = self._read_generation_settings_from_form()
            settings.validate()
        except ValueError as exc:
            messagebox.showerror("Generation Settings", str(exc))
            return

        self.state.generation_settings = settings
        self.state.save(self.paths)
        self.settings_summary_var.set(self._generation_settings_summary())
        if self.pending:
            words = _sentence_word_count(self.pending.sinhala)
            self._set_status(
                f"Settings saved. Current sentence: ~{words} words "
                f"(target {settings.min_words}+)."
            )
        else:
            self._set_status("Generation settings saved.")
        messagebox.showinfo("Generation Settings", "Saved sentence generation settings.")

    def on_refill_queue_now(self) -> None:
        if self.busy or self.recording:
            return
        try:
            settings = self._read_generation_settings_from_form()
            settings.validate()
            self.state.generation_settings = settings
            self.state.save(self.paths)
        except ValueError as exc:
            messagebox.showerror("Generation Settings", str(exc))
            return

        self.busy = True
        self._set_buttons_enabled(False)
        self._set_status("Refilling sentence queue...")

        def work() -> int:
            return refill_sentence_queue(
                self.paths,
                self.state,
                self.prefer_agent,
                force=True,
            )

        def done(added: int | None, error: Exception | None) -> None:
            self.busy = False
            self.settings_summary_var.set(self._generation_settings_summary())
            if error:
                self._set_status(f"Error: {error}")
                messagebox.showerror("Refill Queue", str(error))
            else:
                self._set_status(f"Queued {added or 0} new sentences.")
            self._set_buttons_enabled(True)

        self._run_background(work, done)

    def _bind_keys(self) -> None:
        self.root.bind("<Return>", lambda _event: self.on_record_toggle())
        self.root.bind("s", lambda _event: self.on_skip())
        self.root.bind("S", lambda _event: self.on_skip())
        self.root.bind("q", lambda _event: self.on_quit())
        self.root.bind("Q", lambda _event: self.on_quit())

    def _set_buttons_enabled(self, enabled: bool) -> None:
        if self.train_tab.is_running:
            enabled = False
        if self.live_tab.is_running:
            enabled = False
        state = "normal" if enabled else "disabled"
        self.record_btn.configure(state=state)
        self.skip_btn.configure(state=state)
        self.quit_btn.configure(state=state)
        self.missing_btn.configure(state=state)
        if self.replace_entry is None:
            self.suggest_btn.pack_forget()
        elif enabled and not self.recording:
            if not self.suggest_btn.winfo_ismapped():
                self.suggest_btn.pack(side="left", padx=(8, 0))
            self.suggest_btn.configure(state=state)

    def _set_status(self, message: str) -> None:
        self.status_var.set(message)

    def _set_recording_indicator(self, recording: bool) -> None:
        color = INDICATOR_RECORDING if recording else INDICATOR_READY
        self.indicator_canvas.itemconfigure(self._indicator_circle, fill=color)

    def _set_text(self, widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _update_progress(self) -> None:
        target_sec = self.state.target_hours * 3600
        ratio = self.state.total_duration_sec / target_sec if target_sec else 0.0
        percent = ratio * 100
        lines = [
            f"Progress: {self.state.recorded_count} clips | "
            f"{format_duration(self.state.total_duration_sec)} recorded",
            f"Goal: {self.state.target_hours:.1f} hours | "
            f"{percent:.1f}% {progress_bar(ratio)}",
        ]
        if self.state.current_session_started_at:
            lines.append(f"Session: {self.state.current_session_recorded} clips this session")
        if self.state.sentence_queue:
            lines.append(f"Queued: {len(self.state.sentence_queue)} sentences ready")
        lines.append(self._generation_settings_summary())
        if self.state.skipped_count:
            lines.append(f"Skipped: {self.state.skipped_count} sentences")
        self.progress_var.set("\n".join(lines))

    def _show_sentence(self, pending: PendingSentence) -> None:
        self.pending = pending
        _write_prompt_file(self.paths, pending.sinhala, pending.english)
        self._set_text(self.sinhala_text, pending.sinhala)
        self._set_text(self.english_text, pending.english)
        words = _sentence_word_count(pending.sinhala)
        settings = self.state.generation_settings
        self._set_status(
            f"Press Start Recording when ready. (~{words} words, "
            f"target {settings.min_words}-{settings.max_words})"
        )

    def _run_background(self, work, on_done) -> None:
        def runner() -> None:
            try:
                result = work()
                error = None
            except Exception as exc:  # noqa: BLE001 - surface to UI
                result = None
                error = exc
            self.root.after(0, lambda: on_done(result, error))

        threading.Thread(target=runner, daemon=True).start()

    def _prepare_startup(self) -> None:
        if self.prefer_agent and len(self.state.sentence_queue) < SENTENCE_QUEUE_REFILL_AT:
            refill_sentence_queue(self.paths, self.state, self.prefer_agent)
        return _ensure_pending_sentence(self.state, self.paths, self.prefer_agent)

    def _on_startup_ready(self, pending: PendingSentence | None, error: Exception | None) -> None:
        if error:
            self._set_status(f"Error: {error}")
            messagebox.showerror("Recorder", str(error))
            self._set_buttons_enabled(True)
            return
        if pending:
            self._show_sentence(pending)
        else:
            self._set_status("Press Start Recording when ready.")
        self._update_progress()
        self._set_buttons_enabled(True)

    def _exit_replace_mode(self) -> None:
        self.replace_entry = None
        self.replace_queue = []
        self.suggest_btn.pack_forget()

    def _missing_status(self, entry: dict) -> str:
        remaining = len(self.replace_queue)
        position = remaining - self.replace_queue.index(entry) if entry in self.replace_queue else 1
        return (
            f"Missing clip {entry['id']} ({position}/{remaining}) — "
            "record to replace the missing audio file."
        )

    def _begin_replace_entry(self, entry: dict) -> None:
        self.replace_entry = entry
        pending = pending_from_entry(entry)
        self.pending = pending
        self._show_sentence(pending)
        self._set_status(self._missing_status(entry))
        self._set_buttons_enabled(True)

    def _show_missing_dialog(self, missing: list[dict]) -> None:
        entry = missing[0]
        dialog = tk.Toplevel(self.root)
        dialog.title("Missing Recordings")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(True, True)
        dialog.minsize(520, 320)

        summary = (
            f"Found {len(missing)} missing recording(s).\n"
            "The audio file is gone, but the transcript is still saved."
        )
        ttk.Label(dialog, text=summary, font=self.body_font, wraplength=480).pack(
            anchor="w", padx=12, pady=(12, 8)
        )

        list_frame = ttk.LabelFrame(dialog, text="Missing clips", padding=8)
        list_frame.pack(fill="both", expand=True, padx=12, pady=4)

        lines = []
        for item in missing:
            preview = item.get("transcript", "").strip()
            if len(preview) > 72:
                preview = preview[:69] + "..."
            lines.append(f"{item['id']}: {preview}")
        list_text = tk.Text(list_frame, height=min(8, max(3, len(lines))), wrap="word", font=self.body_font)
        list_text.pack(fill="both", expand=True)
        list_text.insert("1.0", "\n".join(lines))
        list_text.configure(state="disabled")

        detail = ttk.LabelFrame(dialog, text=f"First missing: {entry['id']}", padding=8)
        detail.pack(fill="both", expand=True, padx=12, pady=4)

        ttk.Label(detail, text="සිංහල:", font=self.body_font).pack(anchor="w")
        sinhala_box = tk.Text(detail, height=3, wrap="word", font=self.sinhala_font)
        sinhala_box.pack(fill="x", pady=(2, 6))
        sinhala_box.insert("1.0", entry.get("transcript", ""))
        sinhala_box.configure(state="disabled")

        ttk.Label(detail, text="English:", font=self.body_font).pack(anchor="w")
        english_box = tk.Text(detail, height=2, wrap="word", font=self.body_font)
        english_box.pack(fill="x", pady=(2, 0))
        english_box.insert("1.0", entry.get("translation", ""))
        english_box.configure(state="disabled")

        btn_row = ttk.Frame(dialog)
        btn_row.pack(fill="x", padx=12, pady=12)

        def start_with_original() -> None:
            dialog.destroy()
            self.replace_queue = list(missing)
            self._begin_replace_entry(entry)

        def start_with_new() -> None:
            dialog.destroy()
            self.replace_queue = list(missing)
            self.replace_entry = entry
            self.on_suggest_new_text()

        ttk.Button(btn_row, text="Record Original Text", command=start_with_original).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(btn_row, text="Suggest New Text", command=start_with_new).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(btn_row, text="Cancel", command=dialog.destroy).pack(side="left")

    def on_find_missing(self) -> None:
        if self.busy or self.recording:
            return

        missing = find_missing_entries(self.state, self.paths)
        if not missing:
            messagebox.showinfo("Missing Recordings", "No missing recordings.")
            self._set_status("No missing recordings.")
            return

        self.state.pending = None
        self._show_missing_dialog(missing)

    def on_suggest_new_text(self) -> None:
        if self.busy or self.recording or not self.replace_entry:
            return

        self.busy = True
        self._set_buttons_enabled(False)
        self._set_status("Suggesting a new sentence...")

        entry = self.replace_entry

        def work() -> PendingSentence:
            if len(self.state.sentence_queue) < SENTENCE_QUEUE_REFILL_AT:
                try:
                    refill_sentence_queue(self.paths, self.state, self.prefer_agent)
                except Exception:
                    pass
            sinhala, english, digest = pop_next_sentence(
                paths=self.paths,
                state=self.state,
                prefer_agent=self.prefer_agent,
            )
            return PendingSentence(
                sinhala=sinhala,
                english=english,
                sentence_hash=digest,
                generated_at=utc_now(),
            )

        def done(pending: PendingSentence | None, error: Exception | None) -> None:
            self.busy = False
            if error:
                self._set_status(f"Error: {error}")
                messagebox.showerror("Suggest New Text", str(error))
                self._set_buttons_enabled(True)
                return
            if pending:
                self.pending = pending
                self._show_sentence(pending)
                self._set_status(
                    f"{self._missing_status(entry)} New sentence suggested — record when ready."
                )
            self._set_buttons_enabled(True)

        self._run_background(work, done)

    def _after_replace_saved(self, entry: dict, duration_sec: float) -> None:
        if entry in self.replace_queue:
            self.replace_queue.remove(entry)
        self.replace_entry = None
        self.pending = None
        self._update_progress()
        self._set_status(f"Replaced missing audio for {entry['id']} ({duration_sec:.1f}s).")

        if self.replace_queue:
            next_entry = self.replace_queue[0]
            if messagebox.askyesno(
                "Missing Recordings",
                f"Saved {entry['id']}.\n\n"
                f"Continue with next missing clip ({next_entry['id']})?",
            ):
                self._begin_replace_entry(next_entry)
                return

        self._exit_replace_mode()
        self._load_next_sentence()

    def _load_next_sentence(self) -> None:
        if self.busy:
            return
        self.busy = True
        self._set_buttons_enabled(False)
        self._set_status("Loading next sentence...")

        def work() -> PendingSentence:
            if len(self.state.sentence_queue) < SENTENCE_QUEUE_REFILL_AT:
                try:
                    refill_sentence_queue(self.paths, self.state, self.prefer_agent)
                except Exception:
                    pass
            return _ensure_pending_sentence(self.state, self.paths, self.prefer_agent)

        def done(pending: PendingSentence | None, error: Exception | None) -> None:
            self.busy = False
            if error:
                self._set_status(f"Error: {error}")
                messagebox.showerror("Recorder", str(error))
            elif pending:
                self._show_sentence(pending)
                self._update_progress()
            self._set_buttons_enabled(True)

        self._run_background(work, done)

    def on_record_toggle(self) -> None:
        if self.busy or not self.pending:
            return

        if not self.recording:
            self.recorder = AudioRecorder()
            self.recorder.start()
            self.recording = True
            self._set_recording_indicator(True)
            self.record_btn.configure(text="Stop & Save  (Enter)")
            self.skip_btn.configure(state="disabled")
            self._set_status("Recording... speak now, then press Stop & Save.")
            return

        result = self.recorder.stop() if self.recorder else None
        self.recording = False
        self.recorder = None
        self._set_recording_indicator(False)
        self.record_btn.configure(text="Start Recording  (Enter)")
        self.skip_btn.configure(state="normal")

        if result is None:
            self._set_status("Recording failed.")
            return

        try:
            validate_recording(result)
        except ValueError as exc:
            self._set_status(str(exc))
            messagebox.showwarning("Recording", str(exc))
            return

        temp_path = self.paths.clips / "_recording_temp.wav"
        save_wav(temp_path, result)

        if self.replace_entry and self.pending:
            entry = self.replace_entry
            commit_missing_replacement(
                self.state,
                self.paths,
                entry,
                self.pending,
                temp_path,
                result.duration_sec,
            )
            self._after_replace_saved(entry, result.duration_sec)
            return

        _commit_recording(self.state, self.paths, self.pending, temp_path, result.duration_sec)
        self.pending = None
        self._update_progress()
        self._set_status(
            f"Saved {self.state.entries[-1]['audio_file']} ({result.duration_sec:.1f}s)"
        )
        self._load_next_sentence()

    def on_skip(self) -> None:
        if self.busy or self.recording:
            return

        if self.replace_entry:
            skipped = self.replace_entry
            if skipped in self.replace_queue:
                self.replace_queue.remove(skipped)
            if self.replace_queue:
                self._begin_replace_entry(self.replace_queue[0])
                self._set_status(
                    f"Skipped {skipped['id']}. Loaded next missing clip {self.replace_queue[0]['id']}."
                )
                return
            self._exit_replace_mode()
            self._set_status(f"Skipped {skipped['id']}.")
            self._load_next_sentence()
            return

        self.state.skipped_count += 1
        self.state.pending = None
        self.state.save(self.paths)
        self.pending = None
        self._update_progress()
        self._load_next_sentence()

    def on_quit(self) -> None:
        if self.train_tab.is_running:
            if not messagebox.askyesno(
                "Quit",
                "Fine-tuning is still running. Quit anyway?",
            ):
                return
        if self.live_tab.is_running:
            self.live_tab.stop_if_running()
        if self.recording and self.recorder:
            self.recorder.stop()
            self.recording = False
            self._set_recording_indicator(False)
        self.state.end_session()
        self.state.save(self.paths)
        self.root.destroy()

    def run(self) -> None:
        self._set_buttons_enabled(False)
        self.root.mainloop()


def run_record_gui(paths: DatasetPaths, prefer_agent: bool = True) -> None:
    app = RecorderGuiApp(paths, prefer_agent=prefer_agent)
    app.run()
