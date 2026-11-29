from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .hashing import sentence_hash
from .state import PendingSentence, utc_now

if TYPE_CHECKING:
    from .config import DatasetPaths
    from .state import DatasetState


def find_missing_entries(state: DatasetState, paths: DatasetPaths) -> list[dict[str, Any]]:
    missing: list[dict[str, Any]] = []
    for entry in state.entries:
        audio_path = paths.root / entry["audio_file"]
        if not audio_path.is_file():
            missing.append(entry)
    return sorted(missing, key=lambda item: item["id"])


def pending_from_entry(entry: dict[str, Any]) -> PendingSentence:
    sinhala = entry.get("transcript", "").strip()
    english = entry.get("translation", "").strip()
    digest = entry.get("sentence_hash") or sentence_hash(sinhala)
    return PendingSentence(
        sinhala=sinhala,
        english=english,
        sentence_hash=digest,
        generated_at=utc_now(),
    )


def commit_missing_replacement(
    state: DatasetState,
    paths: DatasetPaths,
    entry: dict[str, Any],
    pending: PendingSentence,
    clip_path: Path,
    duration_sec: float,
) -> None:
    final_path = paths.root / entry["audio_file"]
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if clip_path.resolve() != final_path.resolve():
        clip_path.replace(final_path)

    old_duration = float(entry.get("duration_sec") or 0.0)
    entry["transcript"] = pending.sinhala
    entry["translation"] = pending.english
    entry["sentence_hash"] = pending.sentence_hash
    entry["duration_sec"] = round(duration_sec, 3)
    entry["recorded_at"] = utc_now()

    state.total_duration_sec += duration_sec - old_duration
    state.current_session_recorded += 1
    state.save(paths)
