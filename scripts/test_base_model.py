"""Transcribe one clip with base whisper-small (no fine-tuning)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from faster_whisper import WhisperModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parents[1]
CLIP_ID = sys.argv[1] if len(sys.argv) > 1 else "clip_0001"
BACKEND = sys.argv[2] if len(sys.argv) > 2 else "hf"

entries = json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))
entry = next((e for e in entries if e["id"] == CLIP_ID), None)
if entry is None:
    raise SystemExit(f"Unknown clip id: {CLIP_ID}")

audio_path = ROOT / "data" / entry["audio_file"]
if not audio_path.exists():
    raise SystemExit(
        f"Audio missing: {audio_path}\n"
        f"Expected transcript: {entry.get('transcript', '')}\n"
        "Re-record this clip in the GUI, then run this script again."
    )

expected = entry.get("transcript", "")


def transcribe_hf() -> str:
    sys.path.insert(0, str(ROOT))
    from whisper_train.inference import _load_audio
    from whisper_train.config import LANGUAGE, SAMPLE_RATE, TASK

    audio = _load_audio(audio_path)
    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-small", language=LANGUAGE, task=TASK
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-small",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    model_inputs = {
        key: value.to(device=device, dtype=model.dtype)
        if key == "input_features"
        else value.to(device=device)
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        predicted_ids = model.generate(
            model_inputs["input_features"],
            language=LANGUAGE,
            task=TASK,
            max_new_tokens=256,
        )
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()


def transcribe_ct2() -> str:
    model = WhisperModel(
        "small",
        device="cuda" if torch.cuda.is_available() else "cpu",
        compute_type="float16" if torch.cuda.is_available() else "int8",
    )
    segments, _info = model.transcribe(
        str(audio_path),
        language="si",
        task="transcribe",
        beam_size=5,
        vad_filter=False,
    )
    return "".join(segment.text for segment in segments).strip()


if BACKEND == "ct2":
    output = transcribe_ct2()
    label = "base-whisper-small (faster-whisper)"
else:
    output = transcribe_hf()
    label = "base-whisper-small (HF)"

text = (
    f"Clip: {CLIP_ID}\n"
    f"Audio: {audio_path}\n"
    f"Model: {label}\n\n"
    f"Expected:\n{expected}\n\n"
    f"Base output:\n{output}\n"
)
out = ROOT / "base_model_result.txt"
out.write_text(text, encoding="utf-8-sig")
print(text)
print(f"Saved {out}")
