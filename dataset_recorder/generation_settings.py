from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import (
    AGENT_REQUEST_SIZE,
    SENTENCE_BATCH_SIZE,
    SENTENCE_MAX_WORDS,
    SENTENCE_MIN_WORDS,
    SENTENCE_TARGET_SPOKEN_SEC,
)


@dataclass
class GenerationSettings:
    min_words: int = SENTENCE_MIN_WORDS
    max_words: int = SENTENCE_MAX_WORDS
    target_spoken_sec: str = SENTENCE_TARGET_SPOKEN_SEC
    agent_batch_size: int = SENTENCE_BATCH_SIZE
    agent_request_size: int = AGENT_REQUEST_SIZE

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> GenerationSettings:
        if not data:
            return cls()
        return cls(
            min_words=int(data.get("min_words", SENTENCE_MIN_WORDS)),
            max_words=int(data.get("max_words", SENTENCE_MAX_WORDS)),
            target_spoken_sec=str(data.get("target_spoken_sec", SENTENCE_TARGET_SPOKEN_SEC)),
            agent_batch_size=int(data.get("agent_batch_size", SENTENCE_BATCH_SIZE)),
            agent_request_size=int(data.get("agent_request_size", AGENT_REQUEST_SIZE)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.min_words < 4:
            raise ValueError("Min words must be at least 4.")
        if self.max_words > 40:
            raise ValueError("Max words must be 40 or less.")
        if self.min_words >= self.max_words:
            raise ValueError("Min words must be less than max words.")
        if not self.target_spoken_sec.strip():
            raise ValueError("Target spoken seconds cannot be empty.")
        if self.agent_batch_size < 1 or self.agent_batch_size > 24:
            raise ValueError("Agent queue batch must be between 1 and 24.")
        if self.agent_request_size < self.agent_batch_size:
            raise ValueError("Agent request count must be >= queue batch size.")
        if self.agent_request_size > 32:
            raise ValueError("Agent request count must be 32 or less.")
        if self.agent_request_size > 12:
            # Large requests cause markdown-wrapped responses and English-heavy output.
            self.agent_request_size = 12

    def summary(self) -> str:
        return (
            f"Length target: {self.min_words}-{self.max_words} words "
            f"({self.target_spoken_sec}s spoken) | "
            f"Agent requests {self.agent_request_size}, queues {self.agent_batch_size}"
        )
