from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .config import LANGUAGE, SAMPLE_RATE, TASK


def _load_audio(audio_path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != SAMPLE_RATE:
        import torchaudio

        audio = (
            torchaudio.functional.resample(
                torch.from_numpy(audio).unsqueeze(0),
                sample_rate,
                SAMPLE_RATE,
            )
            .squeeze()
            .numpy()
        )
    return audio


def lookup_expected_transcript(audio_path: Path, dataset_dir: Path) -> str | None:
    dataset_json = dataset_dir / "dataset.json"
    if not dataset_json.exists():
        return None

    entries = json.loads(dataset_json.read_text(encoding="utf-8"))
    audio_path = audio_path.resolve()
    for entry in entries:
        clip = (dataset_dir / entry["audio_file"]).resolve()
        if clip == audio_path:
            return entry.get("transcript", "").strip() or None
    return None


def transcribe_audio(
    audio_path: Path,
    model_dir: Path,
    language: str = "si",
) -> str:
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(model_dir),
        device="cuda" if torch.cuda.is_available() else "cpu",
        compute_type="float16" if torch.cuda.is_available() else "int8",
    )
    segments, _info = model.transcribe(
        str(audio_path),
        language=language,
        task="transcribe",
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
        repetition_penalty=1.1,
        no_speech_threshold=0.3,
    )
    return "".join(segment.text for segment in segments).strip()


def transcribe_hf(
    audio_path: Path,
    model_dir: Path,
) -> str:
    audio = _load_audio(audio_path)

    processor = WhisperProcessor.from_pretrained(model_dir, language=LANGUAGE, task=TASK)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    model_inputs = {}
    for key, value in inputs.items():
        if key == "input_features":
            model_inputs[key] = value.to(device=device, dtype=model.dtype)
        else:
            model_inputs[key] = value.to(device=device)

    with torch.inference_mode():
        predicted_ids = model.generate(
            model_inputs["input_features"],
            language=LANGUAGE,
            task=TASK,
            max_new_tokens=256,
        )
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()


def save_check_result(
    audio_path: Path,
    transcript: str,
    output_file: Path,
    expected: str | None = None,
) -> None:
    lines = [f"Audio: {audio_path.resolve()}", "", f"Model output:\n{transcript}"]
    if expected:
        lines.extend(["", f"Expected:\n{expected}"])
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
