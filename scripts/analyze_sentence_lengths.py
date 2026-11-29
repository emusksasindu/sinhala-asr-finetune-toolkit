import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

entries = json.loads(Path("data/dataset.json").read_text(encoding="utf-8"))
words = [len(e.get("transcript", "").split()) for e in entries]
chars = [len(e.get("transcript", "")) for e in entries]
durs = [e.get("duration_sec", 0) for e in entries if e.get("duration_sec")]

out = Path("sentence_length_stats.txt")
lines = [
    f"clips: {len(entries)}",
    f"words: min={min(words)} max={max(words)} avg={statistics.mean(words):.1f} median={statistics.median(words):.1f}",
    f"chars: min={min(chars)} max={max(chars)} avg={statistics.mean(chars):.1f} median={statistics.median(chars):.1f}",
    f"duration_sec: min={min(durs):.1f} max={max(durs):.1f} avg={statistics.mean(durs):.1f} median={statistics.median(durs):.1f}",
    f"word buckets <8: {sum(1 for w in words if w < 8)}",
    f"word buckets 8-13: {sum(1 for w in words if 8 <= w < 14)}",
    f"word buckets 14+: {sum(1 for w in words if w >= 14)}",
    "",
    "short samples:",
]
for e in entries:
    if len(e["transcript"].split()) < 8:
        lines.append(f"  [{len(e['transcript'].split())}w / {e.get('duration_sec', '?')}s] {e['transcript']}")
        if sum(1 for x in lines if x.startswith("  [")) >= 5:
            break

lines.append("")
lines.append("long samples:")
for e in entries:
    if len(e["transcript"].split()) >= 14:
        lines.append(f"  [{len(e['transcript'].split())}w / {e.get('duration_sec', '?')}s] {e['transcript']}")
        if sum(1 for x in lines if x.startswith("  [") and lines.index(x) > lines.index("long samples:")) >= 5:
            break

out.write_text("\n".join(lines), encoding="utf-8-sig")
print(out.read_text(encoding="utf-8-sig"))
