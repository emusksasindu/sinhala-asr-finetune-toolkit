from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from .audio import AudioRecorder, save_wav, validate_recording
from .config import DatasetPaths
from .display import print_progress_header, print_sentence, say
from .config import SENTENCE_QUEUE_REFILL_AT
from .sentences import pop_next_sentence, refill_sentence_queue, _normalize_sentence_pair
from .state import DatasetState, PendingSentence, utc_now


def _read_choice(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def _wait_for_enter(message: str) -> str:
    say(message)
    say("  [Enter] continue  |  [s] Skip  |  [q] Quit & save")
    choice = _read_choice("> ")
    return choice or "enter"


def _ensure_pending_sentence(
    state: DatasetState,
    paths: DatasetPaths,
    prefer_agent: bool,
) -> PendingSentence:
    if state.pending:
        sinhala, english = _normalize_sentence_pair(
            state.pending.sinhala,
            state.pending.english,
        )
        state.pending.sinhala = sinhala
        state.pending.english = english
        return state.pending

    sinhala, english, digest = pop_next_sentence(
        paths=paths,
        state=state,
        prefer_agent=prefer_agent,
    )
    pending = PendingSentence(
        sinhala=sinhala,
        english=english,
        sentence_hash=digest,
        generated_at=utc_now(),
    )
    state.pending = pending
    state.save(paths)
    return pending


def _commit_recording(
    state: DatasetState,
    paths: DatasetPaths,
    pending: PendingSentence,
    clip_path: Path,
    duration_sec: float,
) -> None:
    state.last_clip_id += 1
    clip_id = f"clip_{state.last_clip_id:04d}"
    final_path = paths.clips / f"{clip_id}.wav"

    if clip_path != final_path:
        clip_path.replace(final_path)

    entry = {
        "id": clip_id,
        "audio_file": f"clips/{clip_id}.wav",
        "transcript": pending.sinhala,
        "translation": pending.english,
        "duration_sec": round(duration_sec, 3),
        "recorded_at": utc_now(),
        "sentence_hash": pending.sentence_hash,
    }

    state.entries.append(entry)
    state.used_sentence_hashes.append(pending.sentence_hash)
    state.recorded_count += 1
    state.current_session_recorded += 1
    state.total_duration_sec += duration_sec
    state.pending = None
    state.save(paths)


def _open_prompt_file(path: Path) -> None:
    if sys.platform != "win32":
        return
    try:
        subprocess.Popen(["notepad.exe", str(path.resolve())])  # noqa: S603
    except OSError:
        pass


def run_record_loop(
    paths: DatasetPaths,
    prefer_agent: bool = True,
    open_prompt: bool = False,
) -> None:
    state = DatasetState.load(paths)
    state.begin_session()
    state.save(paths)

    say("Sinhala Software-Engineering Voice Dataset Recorder")
    say(f"Dataset folder: {paths.root.resolve()}")
    say("Domain: coding prompts with Sinhala + English technical terms")
    print_progress_header(state)

    if prefer_agent and len(state.sentence_queue) < SENTENCE_QUEUE_REFILL_AT:
        say("Preparing sentence queue...")
    refill_sentence_queue(paths, state, prefer_agent)

    say("Press Ctrl+C anytime to quit and save progress.")
    print_progress_header(state)

    try:
        while True:
            pending = _ensure_pending_sentence(state, paths, prefer_agent)
            print_sentence(
                pending.sinhala,
                pending.english,
                prompt_file=paths.current_sentence,
            )
            if open_prompt:
                _open_prompt_file(paths.current_sentence)

            choice = _wait_for_enter("Press Enter to start recording your voice.")
            if choice == "q":
                break
            if choice == "s":
                state.skipped_count += 1
                state.pending = None
                state.save(paths)
                print("Skipped.\n")
                print_progress_header(state)
                continue

            recorder = AudioRecorder()
            recorder.start()
            print()
            print("Recording... speak now.")
            stop_choice = _read_choice("Press Enter when finished to save this clip. ")
            result = recorder.stop()

            if stop_choice == "q":
                print("Quit without saving this clip.")
                break
            if stop_choice == "s":
                state.skipped_count += 1
                state.pending = None
                state.save(paths)
                print("Skipped without saving audio.\n")
                print_progress_header(state)
                continue

            try:
                validate_recording(result)
            except ValueError as exc:
                print(f"Not saved: {exc}")
                print("Try again with the same sentence.\n")
                continue

            temp_path = paths.clips / "_recording_temp.wav"
            save_wav(temp_path, result)
            _commit_recording(state, paths, pending, temp_path, result.duration_sec)

            print(
                f"Saved {state.entries[-1]['audio_file']} "
                f"({result.duration_sec:.1f}s)"
            )
            if len(state.sentence_queue) < SENTENCE_QUEUE_REFILL_AT:
                try:
                    refill_sentence_queue(paths, state, prefer_agent)
                except Exception as exc:  # noqa: BLE001 - keep session alive
                    say(f"Warning: could not refill queue: {exc}")
            print_progress_header(state)

    except KeyboardInterrupt:
        print("\nInterrupted. Saving progress...")
    finally:
        state.end_session()
        state.save(paths)
        print_progress_header(state)
        print("Progress saved to meta.json. Run the same command again to continue.")


def show_status(paths: DatasetPaths) -> None:
    state = DatasetState.load(paths)
    print(f"Dataset folder: {paths.root.resolve()}")
    print(f"Domain: {state.domain}")
    print_progress_header(state)

    if state.pending:
        print("Pending sentence (not recorded yet):")
        print_sentence(
            state.pending.sinhala,
            state.pending.english,
            prompt_file=paths.current_sentence,
        )

    if state.entries:
        last = state.entries[-1]
        print(
            f"Last clip: {last['id']} ({last['duration_sec']}s) "
            f"at {last['recorded_at']}"
        )


def export_csv(paths: DatasetPaths, output: Path | None = None) -> Path:
    state = DatasetState.load(paths)
    target = output or (paths.root / "dataset.csv")

    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "audio_path",
                "transcript",
                "translation",
                "duration_sec",
                "recorded_at",
            ],
        )
        writer.writeheader()
        for entry in state.entries:
            writer.writerow(
                {
                    "id": entry["id"],
                    "audio_path": entry["audio_file"],
                    "transcript": entry["transcript"],
                    "translation": entry["translation"],
                    "duration_sec": entry["duration_sec"],
                    "recorded_at": entry["recorded_at"],
                }
            )

    print(f"Exported {len(state.entries)} rows to {target}")
    return target


def prefill_sentences(
    paths: DatasetPaths,
    prefer_agent: bool,
    count: int,
) -> None:
    state = DatasetState.load(paths)
    refill_sentence_queue(paths, state, prefer_agent, batch_size=count, force=True)
    show_status(paths)
