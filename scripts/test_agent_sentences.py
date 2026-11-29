import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_recorder.config import DatasetPaths, default_dataset_dir
from dataset_recorder.sentences import _generate_with_cursor_agent

paths = DatasetPaths(default_dataset_dir().resolve())
batch = _generate_with_cursor_agent(paths, set(), 3, 100)
print("OK", len(batch))
for sinhala, _english, _digest in batch:
    print("-", sinhala[:80])
