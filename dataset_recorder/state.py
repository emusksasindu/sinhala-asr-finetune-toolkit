from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .config import DATASET_DOMAIN, META_VERSION, TARGET_HOURS_DEFAULT, DatasetPaths
from .generation_settings import GenerationSettings


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PendingSentence:
    sinhala: str
    english: str
    sentence_hash: str
    generated_at: str

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PendingSentence | None:
        if not data:
            return None
        return cls(
            sinhala=data["sinhala"],
            english=data["english"],
            sentence_hash=data["sentence_hash"],
            generated_at=data["generated_at"],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetState:
    version: int = META_VERSION
    domain: str = DATASET_DOMAIN
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    recorded_count: int = 0
    skipped_count: int = 0
    last_clip_id: int = 0
    total_duration_sec: float = 0.0
    target_hours: float = TARGET_HOURS_DEFAULT
    used_sentence_hashes: list[str] = field(default_factory=list)
    sentence_queue: list[dict[str, str]] = field(default_factory=list)
    pending: PendingSentence | None = None
    current_session_started_at: str | None = None
    current_session_recorded: int = 0
    entries: list[dict[str, Any]] = field(default_factory=list)
    generation_settings: GenerationSettings = field(default_factory=GenerationSettings)

    @classmethod
    def load(cls, paths: DatasetPaths) -> DatasetState:
        paths.root.mkdir(parents=True, exist_ok=True)
        paths.clips.mkdir(parents=True, exist_ok=True)

        if paths.meta.exists():
            raw = json.loads(paths.meta.read_text(encoding="utf-8"))
            return cls(
                version=raw.get("version", META_VERSION),
                domain=raw.get("domain", DATASET_DOMAIN),
                created_at=raw.get("created_at", utc_now()),
                updated_at=raw.get("updated_at", utc_now()),
                recorded_count=raw.get("recorded_count", 0),
                skipped_count=raw.get("skipped_count", 0),
                last_clip_id=raw.get("last_clip_id", 0),
                total_duration_sec=raw.get("total_duration_sec", 0.0),
                target_hours=raw.get("target_hours", TARGET_HOURS_DEFAULT),
                used_sentence_hashes=list(raw.get("used_sentence_hashes", [])),
                sentence_queue=list(raw.get("sentence_queue", [])),
                pending=PendingSentence.from_dict(raw.get("pending")),
                current_session_started_at=raw.get("current_session_started_at"),
                current_session_recorded=raw.get("current_session_recorded", 0),
                entries=list(raw.get("entries", [])),
                generation_settings=GenerationSettings.from_dict(
                    raw.get("generation_settings")
                ),
            )

        state = cls()
        state.save(paths)
        return state

    def save(self, paths: DatasetPaths) -> None:
        self.updated_at = utc_now()
        paths.meta.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        paths.dataset.write_text(
            json.dumps(self.entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "domain": self.domain,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "recorded_count": self.recorded_count,
            "skipped_count": self.skipped_count,
            "last_clip_id": self.last_clip_id,
            "total_duration_sec": self.total_duration_sec,
            "target_hours": self.target_hours,
            "used_sentence_hashes": self.used_sentence_hashes,
            "sentence_queue": self.sentence_queue,
            "pending": self.pending.to_dict() if self.pending else None,
            "current_session_started_at": self.current_session_started_at,
            "current_session_recorded": self.current_session_recorded,
            "entries": self.entries,
            "generation_settings": self.generation_settings.to_dict(),
        }

    def begin_session(self) -> None:
        if not self.current_session_started_at:
            self.current_session_started_at = utc_now()
            self.current_session_recorded = 0

    def end_session(self) -> None:
        self.current_session_started_at = None
        self.current_session_recorded = 0

    def existing_sinhala_lines(self) -> list[str]:
        return self.all_known_sinhala_lines()

    def all_known_sinhala_lines(self) -> list[str]:
        lines: list[str] = []
        for entry in self.entries:
            text = entry.get("transcript", "").strip()
            if text:
                lines.append(text)
        for item in self.sentence_queue:
            text = item.get("sinhala", "").strip()
            if text:
                lines.append(text)
        if self.pending:
            lines.append(self.pending.sinhala.strip())
        return lines
