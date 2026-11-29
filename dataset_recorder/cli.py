from __future__ import annotations

import os

# Windows: PyTorch/CT2 and other libs may ship conflicting OpenMP runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
from pathlib import Path

from .console import configure_console
from . import __version__
from .config import TARGET_HOURS_DEFAULT, default_dataset_dir
from .config import DatasetPaths
from .record import export_csv, prefill_sentences, run_record_loop, show_status
from .gui import run_record_gui
from .state import DatasetState


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset-recorder",
        description=(
            "Record a Sinhala software-engineering voice dataset for fast coding "
            "prompt transcription. Uses Cursor agent in an isolated workspace with "
            "batched SWE sentence generation. Progress is saved in meta.json."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=default_dataset_dir(),
        help="Dataset root folder (default: ./data)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    record_parser = subparsers.add_parser(
        "record",
        help="Start or continue interactive recording",
    )
    record_parser.add_argument(
        "--no-agent",
        action="store_true",
        help="Skip Cursor agent; use seed sentences then local fallback only",
    )
    record_parser.add_argument(
        "--open-prompt",
        action="store_true",
        help="Open current_sentence.txt in Notepad when each sentence appears (Windows)",
    )
    record_parser.add_argument(
        "--target-hours",
        type=float,
        default=None,
        help=f"Recording goal in hours (default: {TARGET_HOURS_DEFAULT})",
    )

    gui_parser = subparsers.add_parser(
        "record-gui",
        help="Start recording with Tkinter GUI (better Sinhala font support)",
    )
    gui_parser.add_argument(
        "--no-agent",
        action="store_true",
        help="Skip Cursor agent; use seed sentences then local fallback only",
    )
    gui_parser.add_argument(
        "--target-hours",
        type=float,
        default=None,
        help=f"Recording goal in hours (default: {TARGET_HOURS_DEFAULT})",
    )

    subparsers.add_parser("status", help="Show dataset progress")

    prefill_parser = subparsers.add_parser(
        "prefill",
        help="Pre-generate SWE sentences into the queue without recording",
    )
    prefill_parser.add_argument(
        "--count",
        type=int,
        default=8,
        help="Number of sentences to generate (default: 8)",
    )
    prefill_parser.add_argument(
        "--no-agent",
        action="store_true",
        help="Skip Cursor agent; use seed sentences then local fallback only",
    )

    export_parser = subparsers.add_parser("export-csv", help="Export dataset.csv")
    export_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV output path (default: <dataset-dir>/dataset.csv)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_console()
    print("Starting dataset recorder...", flush=True)
    parser = build_parser()
    args = parser.parse_args(argv)

    paths = DatasetPaths(args.dataset_dir.resolve())

    if args.command == "record":
        if args.target_hours is not None:
            state = DatasetState.load(paths)
            state.target_hours = args.target_hours
            state.save(paths)
        run_record_loop(
            paths,
            prefer_agent=not args.no_agent,
            open_prompt=args.open_prompt,
        )
        return 0

    if args.command == "record-gui":
        if args.target_hours is not None:
            state = DatasetState.load(paths)
            state.target_hours = args.target_hours
            state.save(paths)
        run_record_gui(paths, prefer_agent=not args.no_agent)
        return 0

    if args.command == "status":
        show_status(paths)
        return 0

    if args.command == "prefill":
        prefill_sentences(paths, prefer_agent=not args.no_agent, count=args.count)
        return 0

    if args.command == "export-csv":
        export_csv(paths, args.output)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
