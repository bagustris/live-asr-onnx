# CLI Specification

Use argparse.

Supported options:

--mic                 Run streaming from microphone
--wav PATH            Transcribe WAV file
--model PATH          Optional custom ONNX model
--sample-rate INT     Default 16000
--chunk-size FLOAT    Seconds (default ~0.2)
--threads INT         ONNX CPU threads

Must:

- Validate inputs
- Handle missing mic
- Handle incorrect sample rate
- Provide clear error messages
- Exit gracefully