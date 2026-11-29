import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

audio_path = Path("data/clips/clip_0001.wav")
adapter = Path("models/whisper-si-swe/lora_adapter")

entries = json.loads(Path("data/dataset.json").read_text(encoding="utf-8"))
expected = next(e["transcript"] for e in entries if e["id"] == "clip_0001")

audio, sr = sf.read(audio_path, dtype="float32")
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

processor = WhisperProcessor.from_pretrained(adapter, language="sinhala", task="transcribe")
base = WhisperForConditionalGeneration.from_pretrained(
    "openai/whisper-small",
    torch_dtype=torch.float16,
)
model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload().cuda().eval()

inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
inputs = {k: v.cuda().to(torch.float16) if k == "input_features" else v.cuda() for k, v in inputs.items()}
forced = processor.get_decoder_prompt_ids(language="sinhala", task="transcribe")
with torch.inference_mode():
    ids = model.generate(inputs["input_features"], forced_decoder_ids=forced, max_new_tokens=256)
text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

out = Path("transcription_result.txt")
out.write_text(f"Expected:\n{expected}\n\nLoRA output:\n{text}\n", encoding="utf-8-sig")
print("Wrote", out)
