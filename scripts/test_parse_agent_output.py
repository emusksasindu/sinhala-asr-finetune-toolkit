import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_recorder.sentences import _parse_sentence_batch

text = Path("data/.agent_workspace/last_agent_output.txt").read_text(encoding="utf-8")
extracted = text.split("--- EXTRACTED RESULT ---", 1)[1].strip()
parsed = _parse_sentence_batch(extracted)
print("parsed", len(parsed))
