"""CLI entry point for streaming ASR."""

from __future__ import annotations

import argparse
import signal
import sys

from config import DEFAULT_CHUNK_DURATION, DEFAULT_CPU_THREADS, DEFAULT_MODEL, DEFAULT_SAMPLE_RATE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming ASR — CPU-optimized speech recognition")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mic", action="store_true", help="Stream from microphone")
    mode.add_argument("--wav", type=str, metavar="PATH", help="Transcribe a WAV file")

    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"onnx-asr model name or local ONNX directory (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE,
        help=f"Audio sample rate in Hz (default: {DEFAULT_SAMPLE_RATE})",
    )
    parser.add_argument(
        "--chunk-size", type=float, default=DEFAULT_CHUNK_DURATION,
        help=f"Mic chunk duration in seconds (default: {DEFAULT_CHUNK_DURATION})",
    )
    parser.add_argument(
        "--threads", type=int, default=DEFAULT_CPU_THREADS,
        help=f"ONNX CPU threads (default: {DEFAULT_CPU_THREADS})",
    )

    args = parser.parse_args()

    if args.wav:
        import os
        if not os.path.isfile(args.wav):
            parser.error(f"WAV file not found: {args.wav}")
    if args.sample_rate <= 0:
        parser.error("Sample rate must be positive")
    if args.chunk_size <= 0:
        parser.error("Chunk size must be positive")
    if args.threads < 1:
        parser.error("Thread count must be at least 1")

    return args


def run_mic(args: argparse.Namespace) -> None:
    from asr_engine import ASREngine
    from audio import MicrophoneStream
    from streaming import StreamProcessor

    print(f"Loading model '{args.model}' …")
    engine = ASREngine(model_name=args.model, cpu_threads=args.threads)

    mic = MicrophoneStream(sample_rate=args.sample_rate, chunk_duration=args.chunk_size)
    processor = StreamProcessor(engine, sample_rate=args.sample_rate)

    def on_sigint(_sig: int, _frame: object) -> None:
        print("\n\nStopping …")
        mic.signal_stop()

    signal.signal(signal.SIGINT, on_sigint)

    try:
        mic.start()
    except RuntimeError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        sys.exit(1)

    print("🎤 Listening (Ctrl+C to stop)\n")
    try:
        for chunk in mic.chunks():
            processor.process_chunk(chunk)
    finally:
        processor.flush()
        mic.stop()
        print("\nDone.")


def run_wav(args: argparse.Namespace) -> None:
    from asr_engine import ASREngine
    from audio import load_wav

    print(f"Loading model '{args.model}' …")
    engine = ASREngine(model_name=args.model, cpu_threads=args.threads)

    print(f"Transcribing: {args.wav}\n")
    audio = load_wav(args.wav, target_sr=args.sample_rate)

    results = engine.transcribe_with_timestamps(audio, sample_rate=args.sample_rate)

    if not results:
        print("(no speech detected)")
        return

    for seg in results:
        text = seg.get("text", seg.get("segment", ""))
        start = seg.get("start")
        end = seg.get("end")
        if start is not None and end is not None:
            print(f"  [{start:6.2f}s → {end:6.2f}s]  {text}")
        else:
            print(f"  {text}")

    print(f"\n  Total segments: {len(results)}")


def main() -> None:
    args = parse_args()
    if args.mic:
        run_mic(args)
    else:
        run_wav(args)


if __name__ == "__main__":
    main()
