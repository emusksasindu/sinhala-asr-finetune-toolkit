from __future__ import annotations

import os
import sys


def configure_console() -> None:
    if sys.platform == "win32":
        _configure_windows_console()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)

    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def _configure_windows_console() -> None:
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.SetConsoleOutputCP(65001)
        kernel32.SetConsoleCP(65001)
    except Exception:
        pass

    # Best-effort UTF-8 mode on newer Windows builds.
    for name in ("PYTHONUTF8",):
        os.environ.setdefault(name, "1")


def sinhala_font_tip() -> str:
    if sys.platform != "win32":
        return ""

    return (
        "Tip: If Sinhala looks broken in this terminal, open "
        "data/current_sentence.txt in Notepad, or use Windows Terminal "
        "with font 'Nirmala UI' or 'Iskoola Pota'."
    )
