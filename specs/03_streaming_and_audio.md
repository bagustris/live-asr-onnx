# Streaming and Audio Requirements

## Microphone Mode (--mic)

Requirements:

- Real-time streaming recognition
- Show partial results (overwrite in terminal)
- Show finalized segments clearly
- Do NOT reprint entire transcript repeatedly
- Avoid terminal flickering
- Efficient buffering
- Graceful Ctrl+C handling

You may use:
- sounddevice
- pyaudio
- torchaudio (only if unavoidable)

Keep dependencies minimal.

## Offline Mode (--wav)

- Load WAV file
- Run inference
- Print final transcription
- Must use the same ASR backend as streaming mode

## Latency Optimization

Implement:

- Frame buffering
- Sliding window decoding
- Avoid reprocessing full history
- Incremental decoding if model supports it
- Show timestamps if possible

Briefly explain tradeoffs in comments.