from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faster_whisper import WhisperModel

audio = "data/clips/clip_0001.wav"
expected = "config file එකේ port number එක change කරලා service restart කරන්න"
lines = [f"Expected: {expected}", ""]

for label, model_path, compute in [
    ("base-small", "small", "int8"),
    ("finetuned-ct2-int8", "models/whisper-si-swe/ct2", "int8"),
    ("finetuned-ct2-f16", "models/whisper-si-swe/ct2", "float16"),
    ("finetuned-merged-f16", "models/whisper-si-swe/merged", "float16"),
]:
    try:
        model = WhisperModel(model_path, device="cuda", compute_type=compute)
        segments, info = model.transcribe(audio, language="si", task="transcribe", beam_size=5)
        text = "".join(s.text for s in segments).strip()
        lines.append(f"{label}: {text}")
    except Exception as exc:
        lines.append(f"{label}: ERROR {exc}")

Path("transcription_compare.txt").write_text("\n".join(lines), encoding="utf-8-sig")
print("Wrote transcription_compare.txt")
