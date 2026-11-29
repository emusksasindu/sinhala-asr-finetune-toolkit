from __future__ import annotations

import queue
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from .config import CHANNELS, MIN_DURATION_SEC, SAMPLE_RATE


@dataclass
class RecordingResult:
    audio: np.ndarray
    duration_sec: float
    sample_rate: int = SAMPLE_RATE


class AudioRecorder:
    def __init__(self, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue()

    def _callback(self, indata: np.ndarray, _frames: int, _time, status) -> None:  # noqa: ANN001
        if status:
            print(f"Audio status: {status}")
        self._queue.put(indata.copy())

    def start(self) -> None:
        self._frames = []
        while not self._queue.empty():
            self._queue.get_nowait()

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> RecordingResult:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        while not self._queue.empty():
            self._frames.append(self._queue.get_nowait())

        if not self._frames:
            audio = np.zeros((0, self.channels), dtype="float32")
        else:
            audio = np.concatenate(self._frames, axis=0)

        duration_sec = len(audio) / self.sample_rate if len(audio) else 0.0
        return RecordingResult(audio=audio, duration_sec=duration_sec, sample_rate=self.sample_rate)


def save_wav(path: str | Path, result: RecordingResult) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    audio = result.audio
    if audio.ndim > 1 and audio.shape[1] > 1:
        audio = np.mean(audio, axis=1)
    elif audio.ndim > 1:
        audio = audio[:, 0]

    sf.write(str(output), audio, result.sample_rate, subtype="PCM_16")


def validate_recording(result: RecordingResult) -> None:
    if result.duration_sec < MIN_DURATION_SEC:
        raise ValueError(
            f"Recording too short ({result.duration_sec:.2f}s). "
            f"Minimum is {MIN_DURATION_SEC}s."
        )
