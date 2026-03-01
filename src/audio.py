"""Microphone capture and WAV file loading."""

from __future__ import annotations

import queue
from typing import Generator

import numpy as np
import sounddevice as sd

from config import DEFAULT_CHUNK_DURATION, DEFAULT_SAMPLE_RATE


class MicrophoneStream:
    """Callback-based microphone capture that yields audio chunks."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_duration: float = DEFAULT_CHUNK_DURATION,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration)
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stream: sd.InputStream | None = None

    def _callback(
        self, indata: np.ndarray, frames: int, time_info: object, status: sd.CallbackFlags
    ) -> None:
        if status:
            print(f"⚠ Audio: {status}")
        self._queue.put(indata[:, 0].copy())  # mono float32

    def start(self) -> None:
        """Open the mic stream. Raises RuntimeError if no device found."""
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_size,
                callback=self._callback,
            )
            self._stream.start()
        except sd.PortAudioError as exc:
            raise RuntimeError(
                f"Cannot open microphone (sample rate {self.sample_rate} Hz): {exc}"
            ) from exc

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def chunks(self) -> Generator[np.ndarray, None, None]:
        """Yields float32 mono chunks until signal_stop() is called."""
        while True:
            chunk = self._queue.get()
            if chunk is None:
                break
            yield chunk

    def signal_stop(self) -> None:
        """Unblock the chunk iterator so the main loop can exit."""
        self._queue.put(None)


def load_wav(path: str, target_sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Load a WAV file, convert to mono float32, and resample if needed."""
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        # Simple linear interpolation resample (avoids librosa dependency).
        target_len = int(len(audio) * target_sr / sr)
        indices = np.linspace(0, len(audio) - 1, target_len)
        audio = np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)
    return audio
