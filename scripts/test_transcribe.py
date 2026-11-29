from pathlib import Path

from whisper_train.inference import transcribe_audio, transcribe_hf

audio = Path("data/clips/clip_0001.wav")
expected = "config file එකේ port number එක change කරලා service restart කරන්න"

print("Expected:", expected)
print()

hf = transcribe_hf(audio, Path("models/whisper-si-swe/merged"))
Path("test_hf.txt").write_text(hf, encoding="utf-8")
print("HF merged:", hf)
print()

try:
    ct2 = transcribe_audio(audio, Path("models/whisper-si-swe/ct2"))
    Path("test_ct2.txt").write_text(ct2, encoding="utf-8")
    print("CT2:", ct2)
except Exception as exc:
    print("CT2 error:", exc)
