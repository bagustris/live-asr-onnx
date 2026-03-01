# Project Structure

The final structure must be:

src/
│
├── main.py
├── asr_engine.py
├── streaming.py
├── audio.py
├── config.py
└── requirements.txt

## Responsibilities

- main.py → CLI + orchestration
- asr_engine.py → model loading + inference
- streaming.py → chunking + partial decoding
- audio.py → mic + wav handling
- config.py → tunable parameters

## Code Requirements

- Clean
- Type hinted
- Minimal but clear comments
- No unnecessary abstractions
- Linux-first (Ubuntu compatible)