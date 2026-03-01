# Required Output Format from Claude

Claude must:

1. First explain architectural decisions briefly.
2. Then output full code for all files.
3. Then output installation instructions.
4. Then show example usage.
5. Then provide optional improvements section including:
   - Quantization
   - VAD integration
   - Beam search tuning
   - Faster CPU alternatives (Sherpa-ONNX, Whisper.cpp, Faster-Whisper int8, Vosk, etc.)
6. Main usage is terminal. I will run this app while speaking and keep my terminal open in the bottom part of my display, so other people can read what I have spoken.  

## Strict Constraints

- No Docker
- No web server
- No GUI
- No FastAPI
- No training code
- Inference only
- Keep total LOC reasonable

## Development Philosophy

This is for a speech AI researcher.

It should be:

- Hackable
- Extensible
- Easy to experiment with
- Ready for:
  - phoneme output
  - timestamps
  - confidence scores
  - multilingual extension