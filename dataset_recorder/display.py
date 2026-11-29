from __future__ import annotations

from pathlib import Path

from .state import DatasetState
from .console import sinhala_font_tip


def format_duration(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def progress_bar(ratio: float, width: int = 28) -> str:
    ratio = max(0.0, min(1.0, ratio))
    filled = int(width * ratio)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def say(message: str = "") -> None:
    print(message, flush=True)


def print_progress_header(state: DatasetState) -> None:
    target_sec = state.target_hours * 3600
    ratio = state.total_duration_sec / target_sec if target_sec else 0.0
    percent = ratio * 100

    say()
    say("=" * 56)
    say(
        f" Progress: {state.recorded_count} clips | "
        f"{format_duration(state.total_duration_sec)} recorded"
    )
    say(
        f" Goal:     {state.target_hours:.1f} hours | "
        f"{percent:.1f}% {progress_bar(ratio)}"
    )
    if state.current_session_started_at:
        say(f" Session:  {state.current_session_recorded} clips this session")
    if state.sentence_queue:
        say(f" Queued:   {len(state.sentence_queue)} sentences ready")
    if state.skipped_count:
        say(f" Skipped:  {state.skipped_count} sentences")
    say("=" * 56)
    say()


def print_sentence(
    sinhala: str,
    english: str,
    prompt_file: Path | None = None,
) -> None:
    if prompt_file is not None:
        prompt_file.parent.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(
            "සිංහල (කියවන්න):\n"
            f"{sinhala}\n\n"
            "English:\n"
            f"{english}\n",
            encoding="utf-8-sig",
        )
        say(f"Prompt file: {prompt_file.resolve()}")

    say("සිංහල:")
    say(f"  {sinhala}")
    say()
    say("English:")
    say(f"  {english}")
    say()

    tip = sinhala_font_tip()
    if tip:
        say(tip)
        say()
