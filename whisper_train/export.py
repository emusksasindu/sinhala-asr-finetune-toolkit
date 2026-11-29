from __future__ import annotations

from pathlib import Path


def merge_lora_adapter(adapter_dir: Path, merged_dir: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from .config import LANGUAGE, MODEL_ID, TASK
    processor = WhisperProcessor.from_pretrained(adapter_dir, language=LANGUAGE, task=TASK)

    base = WhisperForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model = model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir))
    processor.save_pretrained(str(merged_dir))
    print(f"Merged model saved to {merged_dir}")
    return merged_dir


def export_to_ct2(merged_dir: Path, ct2_dir: Path, quantization: str = "int8") -> Path:
    import shutil
    import subprocess
    import sys

    ct2_dir.mkdir(parents=True, exist_ok=True)

    converter = shutil.which("ct2-transformers-converter")
    if converter:
        cmd = [
            converter,
            "--model",
            str(merged_dir),
            "--output_dir",
            str(ct2_dir),
            "--quantization",
            quantization,
            "--force",
        ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "ctranslate2.converters.transformers",
            "--model",
            str(merged_dir),
            "--output_dir",
            str(ct2_dir),
            "--quantization",
            quantization,
        ]

    print("Converting to CTranslate2 (faster-whisper)...")
    print(" ".join(cmd))
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            "CTranslate2 conversion failed.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}\n"
            "Try: ct2-transformers-converter --model <merged_dir> --output_dir <ct2_dir> --quantization int8 --force"
        )

    print(f"CTranslate2 model saved to {ct2_dir}")
    return ct2_dir
