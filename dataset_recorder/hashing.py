from __future__ import annotations

import hashlib
import re


def sentence_hash(sinhala: str) -> str:
    normalized = re.sub(r"\s+", " ", sinhala.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
