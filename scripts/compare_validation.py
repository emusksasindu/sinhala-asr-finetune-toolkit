"""Compare two validation_result*.txt files."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse(path: Path) -> list[tuple[str, int, int, bool, str]]:
    text = path.read_text(encoding="utf-8-sig")
    rows: list[tuple[str, int, int, bool, str]] = []
    for block in text.split("--- ")[1:]:
        lines = block.strip().splitlines()
        cid = lines[0].replace(" ---", "")
        exp = lines[1].replace("Expected: ", "")
        sim = lines[4]
        hf_m = re.search(r"HF (\d+)%", sim)
        ct2_m = re.search(r"CT2 (\d+)%", sim)
        hf_sim = int(hf_m.group(1)) if hf_m else 0
        ct2_sim = int(ct2_m.group(1)) if ct2_m else 0
        latin = bool(re.search(r"[A-Za-z]", exp))
        rows.append((cid, hf_sim, ct2_sim, latin, exp))
    return rows


def main() -> None:
    old_path = ROOT / "validation_result_525clips.txt"
    new_path = ROOT / "validation_result.txt"
    old = parse(old_path)
    new = parse(new_path)
    old_map = {r[0]: r for r in old}
    new_map = {r[0]: r for r in new}
    overlap = set(old_map) & set(new_map)
    only_new = set(new_map) - set(old_map)

    print(f"Old: {len(old)} clips | New: {len(new)} clips | Overlap: {len(overlap)} | New in val: {len(only_new)}")
    print()

    hf_improved = hf_worse = ct2_improved = ct2_worse = 0
    for cid in sorted(overlap):
        _, old_hf, old_ct2, _, _ = old_map[cid]
        _, new_hf, new_ct2, _, _ = new_map[cid]
        if new_hf > old_hf:
            hf_improved += 1
        elif new_hf < old_hf:
            hf_worse += 1
        if new_ct2 > old_ct2:
            ct2_improved += 1
        elif new_ct2 < old_ct2:
            ct2_worse += 1

    old_hf_avg = sum(r[1] for r in old) / len(old)
    old_ct2_avg = sum(r[2] for r in old) / len(old)
    new_hf_avg = sum(r[1] for r in new) / len(new)
    new_ct2_avg = sum(r[2] for r in new) / len(new)
    overlap_old_ct2 = sum(old_map[c][2] for c in overlap) / len(overlap)
    overlap_new_ct2 = sum(new_map[c][2] for c in overlap) / len(overlap)

    print("=== Overall ===")
    print(f"{'':12} {'525 clips':>12} {'578 clips':>12} {'Delta':>10}")
    print(f"{'HF avg':12} {old_hf_avg:11.1f}% {new_hf_avg:11.1f}% {new_hf_avg-old_hf_avg:+9.1f}%")
    print(f"{'CT2 avg':12} {old_ct2_avg:11.1f}% {new_ct2_avg:11.1f}% {new_ct2_avg-old_ct2_avg:+9.1f}%")
    print()
    print(f"Same val clips CT2: {overlap_old_ct2:.1f}% -> {overlap_new_ct2:.1f}% ({overlap_new_ct2-overlap_old_ct2:+.1f}%)")
    print(f"Overlap improved/worse CT2: {ct2_improved}/{ct2_worse} unchanged {len(overlap)-ct2_improved-ct2_worse}")
    print(f"Overlap improved/worse HF:  {hf_improved}/{hf_worse}")
    print()

    def bucket(rows, latin: bool) -> tuple[float, int]:
        subset = [r for r in rows if r[3] == latin]
        if not subset:
            return 0.0, 0
        return sum(r[2] for r in subset) / len(subset), len(subset)

    for label, rows in [("Old", old), ("New", new)]:
        swe_avg, swe_n = bucket(rows, True)
        cas_avg, cas_n = bucket(rows, False)
        print(f"{label} SWE (has English): CT2 {swe_avg:.1f}% n={swe_n}")
        print(f"{label} Casual (Sinhala-only): CT2 {cas_avg:.1f}% n={cas_n}")
    print()

    print("=== Worst 8 (new model CT2) ===")
    for cid, hf, ct2, latin, exp in sorted(new, key=lambda r: r[2])[:8]:
        tag = "SWE" if latin else "CASUAL"
        print(f"  {cid} [{tag}] CT2 {ct2}% | {exp[:75]}")
    print()

    if only_new:
        print("=== New val clips only (578-run) ===")
        for cid in sorted(only_new):
            _, hf, ct2, latin, exp = new_map[cid]
            tag = "SWE" if latin else "CASUAL"
            print(f"  {cid} [{tag}] CT2 {ct2}% HF {hf}% | {exp[:75]}")


if __name__ == "__main__":
    main()
