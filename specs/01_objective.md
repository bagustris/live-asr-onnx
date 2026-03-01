# Objective

You are a senior speech AI engineer.

Build a minimal, production-quality streaming ASR application in Python with the following strict requirements:

## Core Goals

- Terminal-based application
- CPU-first (must run efficiently without GPU)
- Lowest possible latency
- Real-time streaming from microphone
- Optional offline transcription from WAV file
- Clean, modular, research-friendly structure

## Entry Commands

The application must support:

python3 main.py --mic
python3 main.py --wav path/to/audio.wav

Keep the implementation minimal, clean, and optimized.
No web server. No GUI. No Docker.
Inference-only.