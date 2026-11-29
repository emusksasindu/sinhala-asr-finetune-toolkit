from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DEFAULT_EPOCHS, DEFAULT_VAL_RATIO, TrainPaths
from .prepare import prepare_splits


def _paths(args: argparse.Namespace) -> TrainPaths:
    return TrainPaths(
        dataset_dir=args.dataset_dir.resolve(),
        output_dir=args.output_dir.resolve(),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-train",
        description="Fine-tune Whisper Small (LoRA) on your Sinhala SWE voice dataset.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data"),
        help="Dataset folder with dataset.json and clips/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/whisper-si-swe"),
        help="Training output directory",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Create train/val splits from dataset.json")
    prep.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)

    train = sub.add_parser("train", help="Run LoRA fine-tuning")
    train.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--grad-accum", type=int, default=8)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument(
        "--qlora",
        action="store_true",
        help="4-bit QLoRA (Linux/bitsandbytes only; default is fp16 LoRA)",
    )

    merge = sub.add_parser("merge", help="Merge LoRA adapter into base model")
    merge.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="LoRA adapter path (default: <output-dir>/lora_adapter)",
    )
    merge.add_argument(
        "--merged-dir",
        type=Path,
        default=None,
        help="Merged model path (default: <output-dir>/merged)",
    )

    ct2 = sub.add_parser("export-ct2", help="Convert merged model to CTranslate2")
    ct2.add_argument(
        "--merged-dir",
        type=Path,
        default=None,
        help="Merged HF model path (default: <output-dir>/merged)",
    )
    ct2.add_argument(
        "--ct2-dir",
        type=Path,
        default=None,
        help="CTranslate2 output (default: <output-dir>/ct2)",
    )
    ct2.add_argument(
        "--quantization",
        choices=["int8", "float16", "float32"],
        default="int8",
    )

    pipe = sub.add_parser(
        "pipeline",
        help="prepare -> train -> merge -> export-ct2 in one go",
    )
    pipe.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    pipe.add_argument("--batch-size", type=int, default=2)
    pipe.add_argument("--grad-accum", type=int, default=8)

    tr = sub.add_parser("transcribe", help="Test transcription on one WAV file")
    tr.add_argument("audio", type=Path)
    tr.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="CT2 dir or merged HF dir",
    )
    tr.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data"),
        help="Dataset folder for expected transcript lookup",
    )
    tr.add_argument(
        "--save",
        type=Path,
        default=Path("transcription_result.txt"),
        help="Save UTF-8 result file for Notepad (default: transcription_result.txt)",
    )
    tr.add_argument(
        "--show-expected",
        action="store_true",
        help="Include expected transcript from dataset.json if available",
    )
    tr.add_argument(
        "--backend",
        choices=["ct2", "hf"],
        default="hf",
        help="Inference backend (default: hf merged model)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    parser = build_parser()
    args = parser.parse_args(argv)
    paths = _paths(args)

    if args.command == "prepare":
        counts = prepare_splits(paths, val_ratio=args.val_ratio)
        print(f"Prepared splits in {paths.splits_dir}")
        print(f"  train: {counts['train']} clips")
        print(f"  val:   {counts['val']} clips")
        return 0

    if args.command == "train":
        from .train_lora import TrainConfig, train_lora

        train_lora(
            paths,
            TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                learning_rate=args.lr,
                qlora=args.qlora,
            ),
        )
        return 0

    if args.command == "merge":
        from .export import merge_lora_adapter

        adapter = args.adapter_dir or (paths.output_dir / "lora_adapter")
        merged = args.merged_dir or (paths.output_dir / "merged")
        merge_lora_adapter(adapter, merged)
        return 0

    if args.command == "export-ct2":
        from .export import export_to_ct2

        merged = args.merged_dir or (paths.output_dir / "merged")
        ct2_dir = args.ct2_dir or (paths.output_dir / "ct2")
        export_to_ct2(merged, ct2_dir, quantization=args.quantization)
        return 0

    if args.command == "pipeline":
        from .export import export_to_ct2, merge_lora_adapter
        from .train_lora import TrainConfig, train_lora

        counts = prepare_splits(paths)
        print(f"Splits: {counts}")
        train_lora(
            paths,
            TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
            ),
        )
        merge_lora_adapter(paths.output_dir / "lora_adapter", paths.output_dir / "merged")
        export_to_ct2(paths.output_dir / "merged", paths.output_dir / "ct2")
        print("\nDone! Fast inference model:")
        print(f"  {paths.output_dir / 'ct2'}")
        return 0

    if args.command == "transcribe":
        from .inference import (
            lookup_expected_transcript,
            save_check_result,
            transcribe_audio,
            transcribe_hf,
        )

        model_dir = args.model_dir or (paths.output_dir / "ct2")
        if args.backend == "ct2":
            text = transcribe_audio(args.audio, model_dir)
        else:
            hf_dir = args.model_dir or (paths.output_dir / "merged")
            text = transcribe_hf(args.audio, hf_dir)

        expected = None
        if args.show_expected:
            expected = lookup_expected_transcript(args.audio, paths.dataset_dir)

        save_check_result(args.audio, text, args.save, expected=expected)
        print(f"Saved result to {args.save.resolve()}")
        if expected:
            print(f"Expected: {expected}")
        print(f"Output:   {text}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
