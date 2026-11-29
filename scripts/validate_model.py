"""Validate fine-tuned Whisper on val split."""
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


class HfTranscriber:
    def __init__(self, model_dir: Path) -> None:
        self.processor = WhisperProcessor.from_pretrained(
            model_dir, language=LANGUAGE, task=TASK
        )
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

    def transcribe(self, audio_path: Path) -> str:
        audio = _load_audio(audio_path)
        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        model_inputs = {
            key: value.to(device=self.device, dtype=self.model.dtype)
            if key == "input_features"
            else value.to(device=self.device)
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            predicted_ids = self.model.generate(
                model_inputs["input_features"],
                language=LANGUAGE,
                task=TASK,
                max_new_tokens=256,
            )
        return self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()


class Ct2Transcriber:
    def __init__(self, model_dir: Path) -> None:
        self.model = WhisperModel(
            str(model_dir),
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_type="float16" if torch.cuda.is_available() else "int8",
        )

    def transcribe(self, audio_path: Path) -> str:
        segments, _info = self.model.transcribe(
            str(audio_path),
            language="si",
            task="transcribe",
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            no_speech_threshold=0.3,
        )
        return "".join(segment.text for segment in segments).strip()


def main() -> None:
    val = json.loads((ROOT / "data/splits/val.json").read_text(encoding="utf-8"))
    hf = HfTranscriber(ROOT / "models/whisper-si-swe/merged")
    ct2 = Ct2Transcriber(ROOT / "models/whisper-si-swe/ct2")

    rows = []
    for item in val:
        audio_path = Path(item["audio_path"])
        expected = item["sentence"]
        try:
            hf_text = hf.transcribe(audio_path)
        except Exception as exc:  # noqa: BLE001
            hf_text = f"ERROR: {exc}"
        try:
            ct2_text = ct2.transcribe(audio_path)
        except Exception as exc:  # noqa: BLE001
            ct2_text = f"ERROR: {exc}"

        rows.append(
            {
                "id": item["id"],
                "expected": expected,
                "hf": hf_text,
                "ct2": ct2_text,
                "hf_exact": norm(hf_text) == norm(expected),
                "ct2_exact": norm(ct2_text) == norm(expected),
                "hf_sim": char_similarity(expected, hf_text),
                "ct2_sim": char_similarity(expected, ct2_text),
            }
        )
        print(f"Done {item['id']}", flush=True)

    hf_exact = sum(r["hf_exact"] for r in rows)
    ct2_exact = sum(r["ct2_exact"] for r in rows)
    hf_avg = sum(r["hf_sim"] for r in rows) / len(rows)
    ct2_avg = sum(r["ct2_sim"] for r in rows) / len(rows)

    lines = [
        f"=== Validation (val set, n={len(rows)}) ===",
        f"HF merged  exact: {hf_exact}/{len(rows)}  avg char-sim: {hf_avg * 100:.1f}%",
        f"CT2 int8    exact: {ct2_exact}/{len(rows)}  avg char-sim: {ct2_avg * 100:.1f}%",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"--- {row['id']} ---",
                f"Expected: {row['expected']}",
                f"HF:       {row['hf']}",
                f"CT2:      {row['ct2']}",
                f"Similarity HF {row['hf_sim'] * 100:.0f}% | CT2 {row['ct2_sim'] * 100:.0f}%",
                "",
            ]
        )

    output = ROOT / "validation_result.txt"
    text = "\n".join(lines)
    output.write_text(text, encoding="utf-8-sig")
    print(text)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
