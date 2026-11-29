from __future__ import annotations

import json
import random
from pathlib import Path

from .config import TrainPaths


def prepare_splits(paths: TrainPaths, val_ratio: float = 0.1, seed: int = 42) -> dict[str, int]:
    if not paths.dataset_json.exists():
        raise FileNotFoundError(f"Dataset not found: {paths.dataset_json}")

    entries = json.loads(paths.dataset_json.read_text(encoding="utf-8"))
    valid = []
    for entry in entries:
        audio = paths.dataset_dir / entry["audio_file"]
        transcript = entry.get("transcript", "").strip()
        if audio.exists() and transcript:
            valid.append(
                {
                    "id": entry["id"],
                    "audio_path": str(audio.resolve()),
                    "sentence": transcript,
                    "translation": entry.get("translation", ""),
                    "duration_sec": entry.get("duration_sec"),
                }
            )

    if len(valid) < 5:
        raise RuntimeError(
            f"Need at least 5 valid clips, found {len(valid)}. Record more audio first."
        )

    rng = random.Random(seed)
    rng.shuffle(valid)

    val_count = max(1, int(len(valid) * val_ratio))
    val_items = valid[:val_count]
    train_items = valid[val_count:]

    paths.splits_dir.mkdir(parents=True, exist_ok=True)
    paths.train_json.write_text(
        json.dumps(train_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths.val_json.write_text(
        json.dumps(val_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "train": len(train_items),
        "val": len(val_items),
        "total": len(valid),
    }
