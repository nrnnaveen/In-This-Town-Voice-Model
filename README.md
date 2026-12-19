# In This Town Voice Generator

A simple, local-first text-to-speech web app that runs on CPU using a single fixed reference voice.

Built with FastAPI, React, and [Audio8 TTS 0.1B INT8](https://huggingface.co/Edge0/audio8-TTS-0.1B-ONNX-INT8) on ONNX Runtime. No GPU, PyTorch, or API keys required.

## Features

- Single fixed reference voice configured once and reused for every generation
- Runs 100% locally on CPU (`~2 GB` peak RAM during inference)
- Real-time generation progress bar
- Built-in audio player with duration, seek bar, and regenerate button
- One-click download as **WAV** (44.1 kHz mono) or **MP3** (192 kbps)
- Clean, minimal dark interface

## Requirements

- **Python** 3.10 – 3.12
- **Node.js** 18+ and npm
- **FFmpeg** (`ffmpeg` and `ffprobe` on `PATH`)
- ~2.5 GB free RAM and ~1 GB disk space for the model weights

## Quick Start

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd single-voice-tts
```

### 2. Set up the backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Download the model

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Edge0/audio8-TTS-0.1B-ONNX-INT8',
    local_dir='model',
    ignore_patterns=['*.jpeg', '*.png', '.gitattributes'],
)
"
```

### 4. Register the reference voice

Make sure your reference audio clip(s) are inside `reference_samples/` and the exact spoken transcript is in `reference_samples/reference_transcript.txt`, then run:

```bash
python prepare_reference.py
cd ..
```

### 5. Build the frontend

```bash
cd frontend
npm install
npm run build
cd ..
```

### 6. Run the app

```bash
./start.sh
```

Open **http://127.0.0.1:8000** in your browser.

## Changing the Reference Voice

You can swap or add clips of the same speaker anytime:

1. Put clean mono/stereo clips (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`) into `reference_samples/`.
   - 6–12 seconds of clear speech without background music works best.
2. Put the exact matching transcript into `reference_samples/reference_transcript.txt`.
3. Re-run the registration script and restart:

```bash
cd backend
.venv/bin/python prepare_reference.py
cd ..
./start.sh
```

Audio is decoded to 44.1 kHz mono PCM with no noise filtering or trimming so the original vocal character stays intact.

## Configuration

Optional environment variables for `./start.sh`:

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8000` | Port for the local server |
| `TTS_THREADS` | `min(6, cpu_count)` | CPU threads used by ONNX Runtime |
| `TTS_VOICE_NAME` | `fixed_voice` | Folder name inside `backend/voices/` |

Example:

```bash
PORT=8080 TTS_THREADS=4 ./start.sh
```

## Development Mode

Run backend and frontend separately with hot reload:

```bash
# Terminal 1
cd backend
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2
cd frontend
npm run dev
```

## Project Layout

```text
.
├── backend/
│   ├── app.py                 # FastAPI server & generation queue
│   ├── prepare_reference.py   # Reference audio prep & encoding
│   ├── requirements.txt       # Python dependencies
│   ├── arktts_runtime/        # Audio8 0.1B INT8 ONNX runtime
│   ├── model/                 # Downloaded weights (gitignored)
│   └── voices/                # Encoded reference voice profile
├── frontend/                  # React + Vite web UI
├── reference_samples/         # Source audio & transcript
├── outputs/                   # Generated WAV/MP3 files (gitignored)
└── start.sh                   # One-command launcher
```

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic, ONNX Runtime, Tokenizers, NumPy, SciPy, SoundFile
- **Frontend:** React 19, Vite 6
- **Audio:** FFmpeg (MP3 encoding & audio decoding)
- **Model:** [Audio8 TTS 0.1B INT8](https://huggingface.co/Edge0/audio8-TTS-0.1B-ONNX-INT8)

## License & Responsible Use

The model weights are subject to the [Audio8 Community License v1.0](https://huggingface.co/Edge0/audio8-TTS-0.1B-ONNX-INT8/blob/main/LICENSE). Only use reference voices that you own or have permission to reproduce.
