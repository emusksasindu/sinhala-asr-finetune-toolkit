from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "openai/whisper-small"
LANGUAGE = "sinhala"
TASK = "transcribe"
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class TrainPaths:
    dataset_dir: Path
    output_dir: Path

    @property
    def dataset_json(self) -> Path:
        return self.dataset_dir / "dataset.json"

    @property
    def clips_dir(self) -> Path:
        return self.dataset_dir / "clips"

    @property
    def splits_dir(self) -> Path:
        return self.dataset_dir / "splits"

    @property
    def train_json(self) -> Path:
        return self.splits_dir / "train.json"

    @property
    def val_json(self) -> Path:
        return self.splits_dir / "val.json"


# Tuned for ~8GB GPU (e.g. GTX 3050)
DEFAULT_BATCH_SIZE = 2
DEFAULT_GRAD_ACCUM = 8
DEFAULT_EPOCHS = 6
DEFAULT_LR = 1e-4
DEFAULT_VAL_RATIO = 0.1
MAX_LABEL_LENGTH = 448
