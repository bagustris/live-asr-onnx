"""Chunked streaming processor with energy-based VAD and partial display.

Approach:
  Audio chunks arrive from the mic every ~200 ms.  An energy-based VAD
  decides whether each chunk is speech or silence.  During speech the
  audio is accumulated in a buffer.  Periodically (PARTIAL_INTERVAL) the
  buffer is transcribed and shown as a partial result that overwrites the
  current terminal line.  After SILENCE_DURATION seconds of silence the
  segment is finalized, printed permanently, and the buffer is cleared.

Tradeoffs:
  - Energy VAD is fast but less accurate than neural VAD (e.g. Silero).
    Swap ENERGY_THRESHOLD or plug in onnx_asr.load_vad("silero") for
    noisy environments.
  - Partial transcriptions re-process the current segment buffer.  This
    is acceptable because segments are short (a few seconds).  For very
    long utterances the buffer is force-flushed at MAX_BUFFER_DURATION.
  - Parakeet is not a streaming model; we simulate streaming via
    repeated offline inference on a growing buffer.  True incremental
    decoding would require a streaming-capable architecture.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from asr_engine import ASREngine
from config import (
    DEFAULT_SAMPLE_RATE,
    ENERGY_THRESHOLD,
    MAX_BUFFER_DURATION,
    MIN_SPEECH_DURATION,
    PARTIAL_INTERVAL,
    SILENCE_DURATION,
)


class StreamProcessor:
    """Feeds audio chunks into the ASR engine with VAD gating."""

    def __init__(self, engine: ASREngine, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.engine = engine
        self.sample_rate = sample_rate
        self._buffer: list[np.ndarray] = []
        self._buf_dur: float = 0.0
        self._in_speech: bool = False
        self._silence_dur: float = 0.0  # audio time since the last speech chunk
        self._last_partial_t: float = 0.0

    # ---- internal helpers ------------------------------------------------

    @staticmethod
    def _rms(audio: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio**2)))

    def _audio(self) -> np.ndarray:
        return np.concatenate(self._buffer) if self._buffer else np.array([], dtype=np.float32)

    def _show_partial(self, text: str) -> None:
        """Overwrite the current line with a partial result."""
        line = text[:115] + "…" if len(text) > 115 else text
        sys.stdout.write(f"\r\033[K  ▸ {line}")
        sys.stdout.flush()

    def _finalize(self, text: str) -> None:
        """Print a finalized segment on its own line."""
        sys.stdout.write("\r\033[K")
        if text.strip():
            print(f"  ● {text.strip()}")

    def _reset(self) -> None:
        self._buffer.clear()
        self._buf_dur = 0.0
        self._in_speech = False
        self._silence_dur = 0.0
        self._last_partial_t = 0.0

    def _speech_long_enough(self) -> bool:
        return self._buf_dur - self._silence_dur >= MIN_SPEECH_DURATION

    def _maybe_show_partial(self) -> None:
        """Transcribe the buffer so far, at most every PARTIAL_INTERVAL seconds."""
        if not self._speech_long_enough():
            return
        if time.monotonic() - self._last_partial_t < PARTIAL_INTERVAL:
            return
        text = self.engine.transcribe(self._audio(), self.sample_rate)
        if text.strip():
            self._show_partial(text.strip())
        # Counted from the end of decoding, so slow decoding cannot starve the mic
        self._last_partial_t = time.monotonic()

    # ---- public API ------------------------------------------------------

    def process_chunk(self, chunk: np.ndarray) -> None:
        """Call once per mic chunk (~200 ms of float32 audio)."""
        energy = self._rms(chunk)
        dur = len(chunk) / self.sample_rate

        if energy > ENERGY_THRESHOLD:
            # Speech detected
            self._in_speech = True
            self._silence_dur = 0.0
            self._buffer.append(chunk)
            self._buf_dur += dur

            # Force-flush if buffer exceeds max (avoids OOM / model limit)
            if self._buf_dur >= MAX_BUFFER_DURATION:
                text = self.engine.transcribe(self._audio(), self.sample_rate)
                self._finalize(text)
                self._reset()
            else:
                self._maybe_show_partial()

        elif self._in_speech:
            # Silence after speech — keep buffering briefly
            self._buffer.append(chunk)
            self._buf_dur += dur
            # Measured in audio time: chunks that queued up while decoding are
            # processed in a burst, so the clock would miss their silence.
            self._silence_dur += dur
            if self._silence_dur >= SILENCE_DURATION:
                # Enough silence → finalize
                if self._speech_long_enough():
                    text = self.engine.transcribe(self._audio(), self.sample_rate)
                    self._finalize(text)
                self._reset()
            else:
                self._maybe_show_partial()

    def flush(self) -> None:
        """Flush remaining buffer (called on shutdown)."""
        if self._buffer and self._speech_long_enough():
            text = self.engine.transcribe(self._audio(), self.sample_rate)
            self._finalize(text)
        self._reset()
