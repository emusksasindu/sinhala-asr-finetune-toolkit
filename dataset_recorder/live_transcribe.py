"""CT2 live / batch transcription helpers for the GUI tab."""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import AudioRecorder, RecordingResult, save_wav
from .config import SAMPLE_RATE, CT2_INITIAL_PROMPT, TRANSCRIBE_TEMP_DIR_NAME

DEFAULT_CHUNK_SEC = 12.0
MIN_CHUNK_SEC = 2.0
MAX_CHUNK_SEC = 30.0
DEFAULT_CT2_DIR = Path("models/whisper-si-swe/ct2")


def resolve_ct2_dir(dataset_root: Path) -> Path:
    """Resolve CT2 model path from dataset dir (usually project/data)."""
    candidate = dataset_root.parent / DEFAULT_CT2_DIR
    if candidate.exists():
        return candidate
    return Path(DEFAULT_CT2_DIR)


def transcribe_temp_dir(dataset_root: Path) -> Path:
    return dataset_root / TRANSCRIBE_TEMP_DIR_NAME


def cleanup_transcribe_temp_wavs(dataset_root: Path) -> int:
    """Delete leftover transcribe temp WAV files (e.g. after a crash)."""
    temp_dir = transcribe_temp_dir(dataset_root)
    if not temp_dir.exists():
        return 0
    removed = 0
    for path in temp_dir.glob("*.wav"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def save_chunk_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    audio = flatten_audio(audio)
    duration_sec = len(audio) / sample_rate if len(audio) else 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(path, RecordingResult(audio=audio, duration_sec=duration_sec, sample_rate=sample_rate))


def flatten_audio(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    return audio.astype(np.float32, copy=False)


def chunk_audio(
    audio: np.ndarray,
    sample_rate: int,
    chunk_sec: float,
    *,
    min_chunk_sec: float = MIN_CHUNK_SEC,
) -> list[np.ndarray]:
    audio = flatten_audio(audio)
    if audio.size == 0:
        return []

    chunk_samples = max(1, int(chunk_sec * sample_rate))
    min_samples = int(min_chunk_sec * sample_rate)
    chunks: list[np.ndarray] = []
    for start in range(0, len(audio), chunk_samples):
        piece = audio[start : start + chunk_samples]
        if len(piece) >= min_samples:
            chunks.append(piece)
    return chunks


@dataclass(frozen=True)
class TranscriptChunk:
    index: int
    start_sec: float
    end_sec: float
    text: str


class LiveAudioCapture(AudioRecorder):
    """Microphone capture that supports incremental chunk reads for live mode."""

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        super().__init__(sample_rate=sample_rate)
        self._processed_samples = 0

    def _drain_queue(self) -> None:
        while not self._queue.empty():
            self._frames.append(self._queue.get_nowait())

    def buffer_audio(self) -> np.ndarray:
        self._drain_queue()
        if not self._frames:
            return np.zeros(0, dtype=np.float32)
        return flatten_audio(np.concatenate(self._frames, axis=0))

    def unprocessed_audio(self) -> np.ndarray:
        audio = self.buffer_audio()
        if self._processed_samples >= len(audio):
            return np.zeros(0, dtype=np.float32)
        return audio[self._processed_samples :]

    def consume_samples(self, count: int) -> None:
        self._processed_samples += max(0, count)

    @property
    def processed_seconds(self) -> float:
        return self._processed_samples / self.sample_rate

    def reset_chunk_cursor(self) -> None:
        self._processed_samples = 0


class Ct2TranscriberSession:
    """Load CT2 once and transcribe numpy audio chunks."""

    def __init__(self, model_dir: Path) -> None:
        if not model_dir.exists():
            raise FileNotFoundError(f"CT2 model not found: {model_dir}")
        import torch
        from faster_whisper import WhisperModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if torch.cuda.is_available() else "int8"
        self.model_dir = model_dir
        self.model = WhisperModel(
            str(model_dir),
            device=device,
            compute_type=compute_type,
        )

    def _transcribe_kwargs(self) -> dict:
        return {
            "language": "si",
            "task": "transcribe",
            "beam_size": 5,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "repetition_penalty": 1.1,
            "no_speech_threshold": 0.3,
            "initial_prompt": CT2_INITIAL_PROMPT,
        }

    def transcribe_array(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        audio = flatten_audio(audio)
        if audio.size == 0:
            return ""
        segments, _info = self.model.transcribe(audio, **self._transcribe_kwargs())
        return "".join(segment.text for segment in segments).strip()

    def transcribe_file(self, audio_path: Path) -> str:
        if not audio_path.exists():
            return ""
        segments, _info = self.model.transcribe(str(audio_path), **self._transcribe_kwargs())
        return "".join(segment.text for segment in segments).strip()


class TranscriptionWorker:
    """Serialize CT2 calls on a background thread."""

    def __init__(
        self,
        transcriber: Ct2TranscriberSession,
        temp_dir: Path,
        session_id: str,
    ) -> None:
        self._transcriber = transcriber
        self._temp_dir = temp_dir
        self._session_id = session_id
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[np.ndarray, int, float, float] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.on_result: Callable[[TranscriptChunk], None] | None = None
        self.on_error: Callable[[Exception, int, float, float], None] | None = None

    def submit(self, audio: np.ndarray, index: int, start_sec: float, end_sec: float) -> None:
        self._queue.put((audio, index, start_sec, end_sec))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            audio, index, start_sec, end_sec = item
            wav_path = self._temp_dir / f"{self._session_id}_chunk_{index:04d}.wav"
            try:
                save_chunk_wav(wav_path, audio)
                text = self._transcriber.transcribe_file(wav_path)
                if self.on_result:
                    self.on_result(
                        TranscriptChunk(
                            index=index,
                            start_sec=start_sec,
                            end_sec=end_sec,
                            text=text,
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                if self.on_error:
                    self.on_error(exc, index, start_sec, end_sec)
            finally:
                wav_path.unlink(missing_ok=True)
