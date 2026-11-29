from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_train.inference import transcribe_audio

audio = Path("data/clips/clip_0001.wav")
expected = "config file එකේ port number එක change කරලා service restart කරන්න"

result = transcribe_audio(audio, Path("models/whisper-si-swe/ct2"))
out = Path("transcription_result.txt")
out.write_text(
    f"Expected:\n{expected}\n\nModel output:\n{result}\n",
    encoding="utf-8-sig",
)
print("Wrote", out.resolve())
