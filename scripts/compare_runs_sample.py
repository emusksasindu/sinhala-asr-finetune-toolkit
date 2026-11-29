"""Compare current model outputs on clips tested in earlier runs."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
from faster_whisper import WhisperModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whisper_train.config import LANGUAGE, SAMPLE_RATE, TASK
from whisper_train.inference import _load_audio

SAMPLES = ["clip_0001", "clip_0006", "clip_0032", "clip_0161"]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def char_similarity(expected: str, actual: str) -> float:
    a, b = norm(expected), norm(actual)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    entries = {e["id"]: e for e in json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))}
    processor = WhisperProcessor.from_pretrained(
        ROOT / "models/whisper-si-swe/merged", language=LANGUAGE, task=TASK
    )
    hf_model = WhisperForConditionalGeneration.from_pretrained(
        ROOT / "models/whisper-si-swe/merged",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model.to(device).eval()
    ct2_model = WhisperModel(
        str(ROOT / "models/whisper-si-swe/ct2"),
        device=device,
        compute_type="float16" if torch.cuda.is_available() else "int8",
    )

    lines: list[str] = []
    for clip_id in SAMPLES:
        entry = entries[clip_id]
        audio_path = ROOT / "data" / entry["audio_file"]
        expected = entry["transcript"]

        audio = _load_audio(audio_path)
        inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        model_inputs = {
            key: value.to(device=device, dtype=hf_model.dtype)
            if key == "input_features"
            else value.to(device=device)
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            predicted_ids = hf_model.generate(
                model_inputs["input_features"],
                language=LANGUAGE,
                task=TASK,
                max_new_tokens=256,
            )
        hf_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

        segments, _ = ct2_model.transcribe(
            str(audio_path),
            language="si",
            task="transcribe",
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            no_speech_threshold=0.3,
        )
        ct2_text = "".join(segment.text for segment in segments).strip()

        lines.extend(
            [
                f"--- {clip_id} (current 261-clip model) ---",
                f"Expected: {expected}",
                f"HF:       {hf_text}",
                f"CT2:      {ct2_text}",
                f"Similarity HF {char_similarity(expected, hf_text) * 100:.0f}% | CT2 {char_similarity(expected, ct2_text) * 100:.0f}%",
                "",
            ]
        )

    out = ROOT / "current_sample_compare.txt"
    out.write_text("\n".join(lines), encoding="utf-8-sig")
    print(out.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    main()
