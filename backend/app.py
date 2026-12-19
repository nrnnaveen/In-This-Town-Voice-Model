#!/usr/bin/env python3
"""Single Voice TTS — FastAPI backend powered by Audio8 0.1B INT8 ONNX Runtime.

Uses ONE fixed locally configured reference voice profile (`fixed_voice`).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from arktts_runtime.runtime import ArkTtsRuntime

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
MODEL_DIR = Path(os.getenv("TTS_MODEL_DIR", str(BACKEND_DIR / "model"))).expanduser()
VOICES_DIR = Path(os.getenv("TTS_VOICES_DIR", str(BACKEND_DIR / "voices"))).expanduser()
OUTPUTS_DIR = Path(os.getenv("TTS_OUTPUTS_DIR", str(PROJECT_DIR / "outputs"))).expanduser()
FRONTEND_DIST = PROJECT_DIR / "frontend" / "dist"
FIXED_VOICE_NAME = os.getenv("TTS_VOICE_NAME", "fixed_voice")
THREADS = int(os.getenv("TTS_THREADS", str(min(6, os.cpu_count() or 4))))
MAX_TEXT_CHARS = 1200

# Estimated codec frames per character for progress bar feedback (Audio8 ~21.5 frames/sec).
EST_FRAMES_PER_CHAR = 1.65

app = FastAPI(title="In This Town Voice Generator API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

runtime: ArkTtsRuntime | None = None
runtime_error: str | None = None
runtime_lock = threading.Lock()
jobs_lock = threading.Lock()
jobs: dict[str, dict[str, Any]] = {}
active_stop_event: threading.Event | None = None

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    seed: int | None = None


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned


def _estimate_max_tokens(text: str) -> int:
    # Generous upper bound so sentences never cut off, capped at runtime limit.
    est = int(len(text) * 2.8) + 120
    return max(96, min(1024, est))


def _load_runtime() -> None:
    global runtime, runtime_error
    try:
        if not (MODEL_DIR / "runtime_manifest.json").is_file():
            runtime_error = f"Model files not found in {MODEL_DIR}."
            return
        if not (VOICES_DIR / FIXED_VOICE_NAME / "codes.npy").is_file():
            runtime_error = (
                f"Fixed reference voice '{FIXED_VOICE_NAME}' is not configured. "
                "Run backend/prepare_reference.py first."
            )
            return
        loaded = ArkTtsRuntime(
            model_dir=MODEL_DIR,
            voices_dir=VOICES_DIR,
            precision=None,
            codec_precision=None,
            threads=THREADS,
        )
        # Validate fixed voice loads cleanly at startup.
        loaded.voices.load(FIXED_VOICE_NAME)
        runtime = loaded
        runtime_error = None
    except Exception as exc:  # noqa: BLE001
        runtime = None
        runtime_error = str(exc)


@app.on_event("startup")
def on_startup() -> None:
    _load_runtime()


def _convert_wav_to_mp3(wav_path: Path, mp3_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "192k",
        str(mp3_path),
    ]
    subprocess.run(cmd, check=True)


def _update_job(job_id: str, **updates: Any) -> None:
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(updates)


def _run_generation(job_id: str, text: str, seed: int) -> None:
    global active_stop_event
    start_time = time.monotonic()
    stop_event = threading.Event()
    audio_id = job_id

    if runtime is None:
        _update_job(job_id, status="failed", stage="Error", error=runtime_error or "Model is not loaded.")
        return

    acquired = runtime_lock.acquire(blocking=False)
    if not acquired:
        _update_job(
            job_id,
            status="failed",
            stage="Busy",
            error="Another generation is currently in progress. Please wait for it to finish.",
        )
        return

    try:
        active_stop_event = stop_event
        _update_job(job_id, status="running", stage="Preparing reference voice…", progress=8)

        max_new_tokens = _estimate_max_tokens(text)
        est_frames = max(25, int(len(text) * EST_FRAMES_PER_CHAR))
        frames: list[np.ndarray] = []

        _update_job(job_id, stage="Generating speech tokens…", progress=15)
        for frame in runtime.iter_codes(
            text=text,
            voice=FIXED_VOICE_NAME,
            max_new_tokens=max_new_tokens,
            temperature=0.5,
            top_p=0.9,
            top_k=50,
            seed=seed,
            stop_event=stop_event,
        ):
            frames.append(frame)
            n = len(frames)
            # Smoothly progress from 15% to 80% during token generation
            ratio = min(0.98, n / max(1, est_frames))
            pct = 15 + int(ratio * 65)
            if n == 1 or n % 4 == 0:
                _update_job(job_id, stage=f"Generating speech… ({n} frames)", progress=pct, frames=n)

        if stop_event.is_set():
            _update_job(job_id, status="failed", stage="Cancelled", error="Generation was cancelled.")
            return

        if not frames:
            raise RuntimeError("The voice model produced no audio frames. Please try again.")

        _update_job(job_id, stage="Decoding audio waveform…", progress=84, frames=len(frames))
        codes = np.stack(frames, axis=1)
        audio = runtime.decode_codes(codes)
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        sample_rate = int(runtime.manifest["sample_rate"])

        # Gentle peak normalization to avoid clipping and ensure consistent loudness
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0.01:
            target_peak = 0.92
            if peak > target_peak or peak < 0.4:
                audio = audio * (target_peak / peak)

        duration_s = float(audio.size) / max(1, sample_rate)

        wav_path = OUTPUTS_DIR / f"{audio_id}.wav"
        mp3_path = OUTPUTS_DIR / f"{audio_id}.mp3"
        sf.write(str(wav_path), audio, sample_rate, subtype="PCM_16")

        _update_job(job_id, stage="Encoding MP3…", progress=94)
        _convert_wav_to_mp3(wav_path, mp3_path)

        elapsed_s = time.monotonic() - start_time
        _update_job(
            job_id,
            status="completed",
            stage="Complete",
            progress=100,
            audio_id=audio_id,
            duration=round(duration_s, 2),
            sample_rate=sample_rate,
            elapsed_s=round(elapsed_s, 2),
            seed=seed,
            wav_url=f"/api/audio/{audio_id}.wav",
            mp3_url=f"/api/audio/{audio_id}.mp3",
            wav_download_url=f"/api/audio/{audio_id}.wav?download=1",
            mp3_download_url=f"/api/audio/{audio_id}.mp3?download=1",
        )
    except Exception as exc:  # noqa: BLE001
        _update_job(
            job_id,
            status="failed",
            stage="Error",
            error=str(exc),
        )
    finally:
        active_stop_event = None
        runtime_lock.release()


def _safe_audio_id(audio_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12,32}", audio_id):
        raise HTTPException(status_code=400, detail="Invalid audio ID.")
    return audio_id


@app.get("/api/health")
def health() -> dict[str, Any]:
    voice_meta = None
    if runtime is not None:
        meta_path = VOICES_DIR / FIXED_VOICE_NAME / "meta.json"
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                voice_meta = {
                    "configured": True,
                    "sample_rate": raw.get("sample_rate"),
                    "source_audio": raw.get("source_audio"),
                    "created_at": raw.get("created_at"),
                }
            except (OSError, json.JSONDecodeError):
                voice_meta = {"configured": True}
    return {
        "ok": runtime is not None,
        "model": "Audio8 TTS 0.1B INT8 (ONNX CPU)",
        "voice": voice_meta or {"configured": False},
        "threads": THREADS,
        "error": runtime_error,
        "busy": runtime_lock.locked(),
        "max_chars": MAX_TEXT_CHARS,
    }


@app.post("/api/generate")
def generate(req: GenerateRequest) -> dict[str, Any]:
    if runtime is None:
        raise HTTPException(status_code=503, detail=runtime_error or "Voice model is not ready.")
    text = _normalize_text(req.text)
    if not text:
        raise HTTPException(status_code=400, detail="Please enter some text to generate speech.")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=400, detail=f"Text exceeds maximum length of {MAX_TEXT_CHARS} characters.")
    if runtime_lock.locked():
        raise HTTPException(status_code=409, detail="A generation is already running. Please wait.")

    job_id = uuid.uuid4().hex[:16]
    seed = req.seed if req.seed is not None else int(time.time() * 1000) % 2_000_000_000

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "Starting generation…",
            "progress": 2,
            "frames": 0,
            "text": text,
            "seed": seed,
            "error": None,
        }

    thread = threading.Thread(target=_run_generation, args=(job_id, text, seed), daemon=True)
    thread.start()
    return {"job_id": job_id, "status": "queued", "seed": seed}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    _safe_audio_id(job_id)
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Generation job not found.")
    return job


@app.get("/api/audio/{audio_id}.{ext}")
def get_audio(audio_id: str, ext: str, download: int = Query(default=0)):
    _safe_audio_id(audio_id)
    ext = ext.lower()
    if ext not in {"wav", "mp3"}:
        raise HTTPException(status_code=400, detail="Supported formats are wav and mp3.")
    path = OUTPUTS_DIR / f"{audio_id}.{ext}"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Generated audio file not found.")
    media_type = "audio/wav" if ext == "wav" else "audio/mpeg"
    filename = f"in-this-town-voice-generator-{audio_id[:8]}.{ext}" if download else None
    if filename:
        return FileResponse(path, media_type=media_type, filename=filename)
    return FileResponse(path, media_type=media_type)


# Serve built React frontend in production mode (when started via start.sh)
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
