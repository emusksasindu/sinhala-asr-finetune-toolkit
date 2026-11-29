from pathlib import Path

from dataset_recorder.generation_settings import GenerationSettings
from dataset_recorder.sentences import _parse_sentence_batch

text = Path("data/.agent_workspace/last_agent_output.txt").read_text(encoding="utf-8")
extracted = text.split("--- EXTRACTED RESULT ---", 1)[1].strip()
settings = GenerationSettings()
try:
    pairs = _parse_sentence_batch(extracted, settings)
    print("OK", len(pairs))
except Exception as exc:
    print("ERR", exc)
