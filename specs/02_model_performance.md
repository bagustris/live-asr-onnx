# Model and Performance Requirements

## Target Model

Primary target:
- nemo-parakeet-tdt-0.6b-v2

Preferred format:
- ONNX (with onnx-asr library)

If this model is not ideal for CPU or streaming:
- Propose a better alternative
- Clearly explain why
- Implement the best production-ready option
- Keep model-loading modular so models can be swapped

## Performance Constraints

- CPU-only by default
- Use ONNX Runtime optimizations:
  - intra_op_num_threads tuning
  - graph optimization level
  - Enable dynamic quantization if beneficial
- Avoid PyTorch inference unless absolutely necessary
- Target sub-second latency for partial transcription
- Streaming chunk size optimized for low latency (~160–320 ms)

Minimize dependencies.
