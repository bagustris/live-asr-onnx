# live-asr-onnx

> CPU-first, real-time speech recognition in your terminal — powered by ONNX Runtime and NeMo Parakeet.

A minimal, hackable streaming ASR application built for speech AI researchers. Transcribe live microphone input or WAV files directly from the command line, with no GPU, no web server, and no GUI required.

## Features

- **Real-time streaming** from microphone with partial and finalized transcript display
- **WAV file transcription** as timestamped segments
- **CPU-optimized** inference via ONNX Runtime (no GPU needed)
- **Energy-based VAD** for speech/silence detection with configurable thresholds
- **Modular design** — swap models, VAD backends, or audio sources with minimal changes
- Sub-second partial transcription latency (~200 ms chunks)
- Graceful `Ctrl+C` handling with buffer flush

## Requirements

- Python 3.9+
- Linux (Ubuntu recommended; macOS should work)
- A working microphone (for `--mic` mode)

## Installation

```bash
cd src
pip install -r requirements.txt
```

The default model (`nemo-parakeet-tdt-0.6b-v2`) is downloaded automatically from HuggingFace on first run.

> [!NOTE]
> The first run will download ~1.2 GB of model weights. Subsequent runs load from cache.

## Usage

### Live microphone transcription

```bash
python3 src/main.py --mic
```

Speak into your microphone. Partial results appear on the current line (prefixed with `▸`) and are replaced by finalized segments (prefixed with `●`) when silence is detected.

### Transcribe a WAV file

```bash
python3 src/main.py --wav path/to/audio.wav
```

Outputs timestamped segments:

```
  [  0.42s →  3.81s]  Hello, this is a test recording.
  [  4.10s →  7.55s]  The transcription runs entirely on CPU.

  Total segments: 2
```

### All options

```
usage: main.py (--mic | --wav PATH) [options]

  --mic                   Stream from microphone
  --wav PATH              Transcribe a WAV file

  --model NAME            onnx-asr model name or local ONNX directory
                          (default: nemo-parakeet-tdt-0.6b-v2)
  --sample-rate INT       Audio sample rate in Hz (default: 16000)
  --chunk-size FLOAT      Mic chunk duration in seconds (default: 0.2)
  --threads INT           ONNX CPU thread count (default: 4)
```

## Project Structure

```
src/
├── main.py          # CLI entry point and orchestration
├── asr_engine.py    # Model loading and ONNX inference
├── streaming.py     # Chunked streaming processor with VAD
├── audio.py         # Microphone stream and WAV loading
├── config.py        # Tunable parameters (thresholds, defaults)
└── requirements.txt
```

## Configuration

All tunable parameters live in `src/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `DEFAULT_MODEL` | `nemo-parakeet-tdt-0.6b-v2` | onnx-asr model name |
| `DEFAULT_SAMPLE_RATE` | `16000` | Audio sample rate (Hz) |
| `DEFAULT_CHUNK_DURATION` | `0.2` | Mic chunk size (seconds) |
| `DEFAULT_CPU_THREADS` | `4` | ONNX Runtime thread count |
| `ENERGY_THRESHOLD` | `0.01` | RMS threshold for speech detection |
| `SILENCE_DURATION` | `1.0` | Seconds of silence to finalize a segment |
| `PARTIAL_INTERVAL` | `0.5` | Seconds between partial transcription updates |
| `SEGMENT_PAUSE` | `1.0` | Pause that starts a new segment in `--wav` mode |
| `MAX_BUFFER_DURATION` | `20.0` | Max buffer length before forced flush |

## Extending the Project

The codebase is intentionally hackable. Some common experiments:

- **Swap the model**: pass `--model nemo-parakeet-tdt-0.6b-v3` for the multilingual variant, or point to a local ONNX directory (its `config.json` must name the `model_type`, as in the onnx-asr models on HuggingFace).
- **Neural VAD**: replace the energy-based VAD in `streaming.py` with `onnx_asr.load_vad("silero")` for noisy environments.
- **Timestamps in streaming**: the `ASREngine.transcribe_with_timestamps()` method is already wired — adapt `StreamProcessor` to emit per-word timestamps.
- **Confidence scores / phonemes**: extend `ASREngine` to expose additional outputs from the ONNX model's logits.
- **Alternative backends**: the `ASREngine` class can be swapped for Sherpa-ONNX, Faster-Whisper (int8), or Vosk with minimal changes to `streaming.py`.

> [!TIP]
> Lower `ENERGY_THRESHOLD` to catch softer speech, or increase `SILENCE_DURATION` to avoid cutting segments too early.
