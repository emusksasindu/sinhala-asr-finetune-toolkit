from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_GRAD_ACCUM,
    DEFAULT_LR,
    LANGUAGE,
    MAX_LABEL_LENGTH,
    MODEL_ID,
    SAMPLE_RATE,
    TASK,
    TrainPaths,
)


@dataclass
class TrainConfig:
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    grad_accum: int = DEFAULT_GRAD_ACCUM
    learning_rate: float = DEFAULT_LR
    qlora: bool = False
    lora_r: int = 32
    lora_alpha: int = 64


class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor: WhisperProcessor, decoder_start_token_id: int):
        self.processor = processor
        self.decoder_start_token_id = decoder_start_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch


def _load_split(path: Path) -> Dataset:
    items = json.loads(path.read_text(encoding="utf-8"))
    return Dataset.from_list(items)


def _load_audio(audio_path: str) -> np.ndarray:
    audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != SAMPLE_RATE:
        import torchaudio

        waveform = torchaudio.functional.resample(
            torch.from_numpy(audio).unsqueeze(0),
            sample_rate,
            SAMPLE_RATE,
        )
        audio = waveform.squeeze().numpy()
    return audio


def _prepare_example(
    batch: dict,
    processor: WhisperProcessor,
) -> dict:
    audio = _load_audio(batch["audio_path"])
    batch["input_features"] = processor.feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
    return batch


def train_lora(paths: TrainPaths, config: TrainConfig) -> Path:
    if not paths.train_json.exists() or not paths.val_json.exists():
        raise FileNotFoundError(
            "Train/val splits missing. Run: python -m whisper_train prepare"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("Warning: CUDA not found. Training on CPU will be very slow.")

    processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)
    tokenizer = processor.tokenizer

    load_kwargs: dict = {}
    if config.qlora:
        try:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            load_kwargs["device_map"] = "auto"
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "QLoRA requested but bitsandbytes is unavailable on this system. "
                "Use LoRA without --qlora on Windows."
            ) from exc

    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        **load_kwargs,
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    if config.qlora:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = _load_split(paths.train_json)
    val_ds = _load_split(paths.val_json)

    train_ds = train_ds.map(
        lambda x: _prepare_example(x, processor),
        remove_columns=train_ds.column_names,
    )
    val_ds = val_ds.map(
        lambda x: _prepare_example(x, processor),
        remove_columns=val_ds.column_names,
    )

    paths.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(paths.output_dir),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.grad_accum,
        learning_rate=config.learning_rate,
        num_train_epochs=config.epochs,
        warmup_steps=10,
        fp16=device == "cuda",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        predict_with_generate=True,
        generation_max_length=MAX_LABEL_LENGTH,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["tensorboard"],
        save_total_limit=2,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        label_names=["labels"],
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        processing_class=processor,
    )

    trainer.train()
    trainer.save_model(str(paths.output_dir / "lora_adapter"))
    processor.save_pretrained(str(paths.output_dir / "lora_adapter"))

    adapter_dir = paths.output_dir / "lora_adapter"
    print(f"Training complete. LoRA adapter saved to {adapter_dir}")
    return adapter_dir
