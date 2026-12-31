"""ASR model loading and inference via onnx-asr (ONNX Runtime)."""

from __future__ import annotations

import os

import numpy as np
import onnx_asr
import onnxruntime as rt

from config import (
    DEFAULT_CPU_THREADS,
    DEFAULT_MODEL,
    DEFAULT_SAMPLE_RATE,
    SEGMENT_PAUSE,
)


def group_tokens(
    tokens: list[str], timestamps: list[float], pause: float = SEGMENT_PAUSE
) -> list[dict]:
    """Group timed tokens into segments: {"text", "start", "end"} in seconds.

    A segment ends at a sentence end (. ? !) or before a pause. Tokens only have a
    start time, so "end" is the start of the segment's last token.
    """
    segments: list[dict] = []
    new_segment = True
    for token, time in zip(tokens, timestamps):
        starts_word = token[:1] in (" ", "\u2581")
        if segments and starts_word and time - segments[-1]["end"] >= pause:
            new_segment = True
        # Sentence ends only count before a new word, so "3.5" stays together
        if segments and starts_word and segments[-1]["text"].rstrip().endswith((".", "?", "!")):
            new_segment = True
        if new_segment:
            segments.append({"text": "", "start": time, "end": time})
            new_segment = False
        segments[-1]["text"] += token.replace("\u2581", " ")
        segments[-1]["end"] = time
    for segment in segments:
        segment["text"] = segment["text"].strip()
    return [segment for segment in segments if segment["text"]]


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
        # ONNX Runtime has its own thread pool and ignores OMP_NUM_THREADS
        options = rt.SessionOptions()
        options.intra_op_num_threads = cpu_threads

        path = None
        if os.path.isdir(model_name):
            # The model type is read from config.json in the directory. The name must
            # contain a "/", or onnx-asr takes it as the name of a known model.
            model_name = path = os.path.abspath(model_name)

        self._model = onnx_asr.load_model(model_name, path, sess_options=options)
        self._model_ts = self._model.with_timestamps()

    def transcribe(self, audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> str:
        """Fast transcription (used for streaming partials/finals)."""
        if audio.size == 0:
            return ""
        return self._model.recognize(audio, sample_rate=sample_rate)

    def transcribe_with_timestamps(
        self, audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> list[dict]:
        """Transcription as timed segments (used for --wav mode)."""
        if audio.size == 0:
            return []
        result = self._model_ts.recognize(audio, sample_rate=sample_rate)
        if result.tokens and result.timestamps:
            return group_tokens(result.tokens, result.timestamps)
        # The model gives no timestamps: one segment without times
        return [{"text": result.text}] if result.text.strip() else []
