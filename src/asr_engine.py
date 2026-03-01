"""ASR model loading and inference via onnx-asr (ONNX Runtime)."""

from __future__ import annotations

import os

import numpy as np
import onnx_asr

from config import DEFAULT_CPU_THREADS, DEFAULT_MODEL, DEFAULT_SAMPLE_RATE


class ASREngine:
    """CPU-optimized Parakeet TDT inference via onnx-asr.

    model_name accepts any onnx-asr supported name, e.g.:
      - "nemo-parakeet-tdt-0.6b-v2"  (default, English)
      - "nemo-parakeet-tdt-0.6b-v3"  (multilingual)
      - or a local ONNX model directory path
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cpu_threads: int = DEFAULT_CPU_THREADS,
    ) -> None:
        # ONNX Runtime threading via environment variables
        os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
        os.environ["OMP_WAIT_POLICY"] = "ACTIVE"

        self._model = onnx_asr.load_model(model_name)
        self._model_ts = self._model.with_timestamps()

    def transcribe(self, audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> str:
        """Fast transcription (used for streaming partials/finals)."""
        if audio.size == 0:
            return ""
        return self._model.recognize(audio, sample_rate=sample_rate)

    def transcribe_with_timestamps(
        self, audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> list[dict]:
        """Transcription with token-level timestamps (used for --wav mode)."""
        if audio.size == 0:
            return []
        result = self._model_ts.recognize(audio, sample_rate=sample_rate)
        # onnx-asr with_timestamps returns structured token results
        if isinstance(result, str):
            # Fallback: model doesn't support timestamps, return single segment
            return [{"text": result}] if result.strip() else []
        return result
