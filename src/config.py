"""Tunable parameters for ASR application."""

# Audio
DEFAULT_SAMPLE_RATE: int = 16000
DEFAULT_CHUNK_DURATION: float = 0.2  # seconds per mic chunk (~160–320 ms range)

# Model (onnx-asr model name, downloaded from HuggingFace)
DEFAULT_MODEL: str = "nemo-parakeet-tdt-0.6b-v2"
DEFAULT_CPU_THREADS: int = 4

# Streaming / VAD
# Tradeoff: lower threshold → catches softer speech but also more noise.
ENERGY_THRESHOLD: float = 0.01
SILENCE_DURATION: float = 1.0   # seconds of silence to finalize a segment
PARTIAL_INTERVAL: float = 0.5   # seconds between partial transcriptions
MIN_SPEECH_DURATION: float = 0.3 # ignore segments shorter than this
SEGMENT_PAUSE: float = 1.0      # --wav mode: a pause this long starts a new segment
MAX_BUFFER_DURATION: float = 20.0  # onnx-asr/parakeet max is ~24 min, but keep short for latency
