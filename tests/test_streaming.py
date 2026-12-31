"""Run with: python -m pytest (no model is downloaded)"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import asr_engine  # noqa: E402
import streaming  # noqa: E402
from asr_engine import group_tokens  # noqa: E402

SR = 16000
SPEECH = np.full(SR // 5, 0.1, dtype=np.float32)
SILENCE = np.zeros(SR // 5, dtype=np.float32)


class FakeEngine:
    def __init__(self):
        self.durations = []

    def transcribe(self, audio, sample_rate):
        self.durations.append(round(len(audio) / sample_rate, 1))
        return "hello"


@pytest.fixture
def clock(monkeypatch):
    """Each reading of the clock is one chunk (0.2 s) later."""
    now = [0.0]

    def monotonic():
        now[0] += 0.2
        return now[0]

    monkeypatch.setattr(streaming.time, "monotonic", monotonic)


def test_partials_are_shown_before_the_final_text(clock, capsys):
    engine = FakeEngine()
    processor = streaming.StreamProcessor(engine, SR)
    for _ in range(10):
        processor.process_chunk(SPEECH)
    assert engine.durations, "nothing was transcribed while speaking"
    out = capsys.readouterr().out
    assert "▸ hello" in out and "●" not in out

    for _ in range(5):
        processor.process_chunk(SILENCE)
    assert capsys.readouterr().out.count("● hello") == 1


def test_silence_is_measured_in_audio_time(monkeypatch, capsys):
    # A burst of queued chunks: the clock does not move at all
    monkeypatch.setattr(streaming.time, "monotonic", lambda: 0.0)
    processor = streaming.StreamProcessor(FakeEngine(), SR)
    for chunk in [SPEECH] * 3 + [SILENCE] * 5:
        processor.process_chunk(chunk)
    assert "● hello" in capsys.readouterr().out


def test_short_noise_is_ignored(clock):
    engine = FakeEngine()
    processor = streaming.StreamProcessor(engine, SR)
    for chunk in [SPEECH] + [SILENCE] * 6:
        processor.process_chunk(chunk)
    assert engine.durations == []


def test_group_tokens_splits_at_sentences_and_pauses():
    tokens = [" It", " is", " 3", ".", "5", ".", " Good", ".", " And", " then"]
    times = [0.4, 0.6, 0.8, 0.9, 1.0, 1.2, 1.5, 1.7, 2.0, 4.0]
    assert group_tokens(tokens, times) == [
        {"text": "It is 3.5.", "start": 0.4, "end": 1.2},
        {"text": "Good.", "start": 1.5, "end": 1.7},
        {"text": "And", "start": 2.0, "end": 2.0},
        {"text": "then", "start": 4.0, "end": 4.0},
    ]


def test_model_can_be_a_local_directory(monkeypatch, tmp_path):
    calls = []

    class FakeModel:
        def with_timestamps(self):
            return self

    def load_model(model, path=None, **kwargs):
        calls.append((model, path))
        return FakeModel()

    monkeypatch.setattr(asr_engine.onnx_asr, "load_model", load_model)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "my-model").mkdir()
    asr_engine.ASREngine("my-model")
    asr_engine.ASREngine("nemo-parakeet-tdt-0.6b-v2")
    local = str(tmp_path / "my-model")
    assert calls == [(local, local), ("nemo-parakeet-tdt-0.6b-v2", None)]
