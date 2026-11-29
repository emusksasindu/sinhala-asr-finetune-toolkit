import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_recorder.sentences import _normalize_sentence_pair, _parse_markdown_table

table = Path("data/.agent_workspace/last_agent_output.txt").read_text(encoding="utf-8")
extracted = table.split("--- EXTRACTED RESULT ---", 1)[1]
rows = _parse_markdown_table(extracted)
assert rows, "expected rows"
sinhala, english = rows[0]
assert _normalize_sentence_pair(english, sinhala) == (sinhala, english)
assert "unit tests" in english.lower() or "build" in english.lower()
assert any("\u0d80" <= ch <= "\u0dff" for ch in sinhala), sinhala

swapped = _normalize_sentence_pair(
    "All unit tests must pass before we release to production.",
    "production එකට release කරන්න කලින් unit tests හැම එකම pass වෙන්න ඕන.",
)
assert swapped[0].startswith("production"), swapped
assert swapped[1].startswith("All unit"), swapped
print("OK", swapped[0][:40], "|", swapped[1][:40])
