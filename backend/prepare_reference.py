#!/usr/bin/env python3
"""Prepare and register the fixed reference voice profile from reference_samples/.

Run this once whenever you add or replace reference audio samples in
../reference_samples/ (with matching text in reference_transcript.txt).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
DEFAULT_SAMPLES_DIR = PROJECT_DIR / "reference_samples"
DEFAULT_MODEL_DIR = BACKEND_DIR / "model"
DEFAULT_VOICES_DIR = BACKEND_DIR / "voices"
DEFAULT_REF_OUTPUT = BACKEND_DIR / "reference" / "reference_voice.wav"
DEFAULT_VOICE_NAME = "fixed_voice"

SUPPORTED_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".webm"}
TARGET_SAMPLE_RATE = 44100


def ffprobe_info(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def convert_to_clean_wav(src: Path, dst: Path, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    """Decode audio to mono PCM WAV with NO destructive filtering or trimming.

    Preserves the speaker's original vocal texture, pitch contour, breath,
    room tone, and high-frequency presence for faithful voice conditioning.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def analyze_audio(path: Path) -> dict:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    duration = mono.size / max(1, sr)
    rms = float(np.sqrt(np.mean(mono**2))) if mono.size else 0.0
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms_db = 20.0 * np.log10(max(rms, 1e-9))
    peak_db = 20.0 * np.log10(max(peak, 1e-9))
    clipping_ratio = float(np.mean(np.abs(mono) >= 0.99))
    return {
        "file": path.name,
        "sample_rate": int(sr),
        "duration_s": round(duration, 3),
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "clipping_ratio": round(clipping_ratio, 5),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and register fixed reference voice.")
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--voices-dir", type=Path, default=DEFAULT_VOICES_DIR)
    parser.add_argument("--output-wav", type=Path, default=DEFAULT_REF_OUTPUT)
    parser.add_argument("--voice-name", default=DEFAULT_VOICE_NAME)
    parser.add_argument("--text", default="", help="Exact transcript of the combined reference audio.")
    parser.add_argument("--text-file", type=Path, default=None)
    args = parser.parse_args()

    # Load transcript
    ref_text = args.text.strip()
    if not ref_text:
        transcript_path = args.text_file or (args.samples_dir / "reference_transcript.txt")
        if transcript_path.is_file():
            ref_text = " ".join(transcript_path.read_text(encoding="utf-8").strip().split())
    if not ref_text:
        print("ERROR: Reference transcript is empty. Pass --text or create reference_samples/reference_transcript.txt", file=sys.stderr)
        return 1

    samples = sorted(
        p for p in args.samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not samples:
        print(f"ERROR: No audio samples found in {args.samples_dir}", file=sys.stderr)
        return 1

    tmp_dir = args.output_wav.parent / "_tmp_cleaned"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cleaned_segments: list[np.ndarray] = []
    report: list[dict] = []
    pause = np.zeros(int(TARGET_SAMPLE_RATE * 0.25), dtype=np.float32)

    print(f"Found {len(samples)} reference sample(s):")
    for idx, sample in enumerate(samples):
        clean_wav = tmp_dir / f"clean_{idx:02d}.wav"
        convert_to_clean_wav(sample, clean_wav, TARGET_SAMPLE_RATE)
        stats = analyze_audio(clean_wav)
        stats["original_file"] = sample.name
        report.append(stats)
        print(f"  [{idx + 1}] {sample.name}: {stats['duration_s']}s, {stats['sample_rate']}Hz, RMS {stats['rms_db']} dB, Peak {stats['peak_db']} dB, clip {stats['clipping_ratio']}")

        seg, _ = sf.read(str(clean_wav), dtype="float32")
        if seg.ndim > 1:
            seg = seg.mean(axis=1)
        if cleaned_segments:
            cleaned_segments.append(pause)
        cleaned_segments.append(seg)

    combined = np.concatenate(cleaned_segments)
    total_duration = combined.size / TARGET_SAMPLE_RATE
    if total_duration > 28.0:
        print(f"WARNING: Combined audio is {total_duration:.2f}s (>28s). Truncating cleanly to 28.0s for optimal conditioning.")
        combined = combined[: int(TARGET_SAMPLE_RATE * 28.0)]
        total_duration = 28.0

    # Safety peak limit only if the signal would actually clip
    max_amp = float(np.max(np.abs(combined)))
    if max_amp > 0.98:
        combined = combined * (0.98 / max_amp)

    args.output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output_wav), combined, TARGET_SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved cleaned reference audio: {args.output_wav} ({total_duration:.2f}s)")

    # Cleanup temp wavs
    for f in tmp_dir.glob("*.wav"):
        f.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    # Save analysis report
    report_path = args.output_wav.parent / "reference_analysis.json"
    report_path.write_text(
        json.dumps(
            {
                "voice_name": args.voice_name,
                "reference_text": ref_text,
                "total_duration_s": round(total_duration, 3),
                "sample_rate": TARGET_SAMPLE_RATE,
                "samples": report,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Register using Audio8 ONNX FP16 codec encoder
    sys.path.insert(0, str(BACKEND_DIR))
    from arktts_runtime.registration import VoiceRegistration

    runtime_manifest_path = args.model_dir / "runtime_manifest.json"
    if not runtime_manifest_path.is_file():
        print(f"ERROR: Model not found at {args.model_dir}. Download Edge0/audio8-TTS-0.1B-ONNX-INT8 first.", file=sys.stderr)
        return 1
    runtime_manifest = json.loads(runtime_manifest_path.read_text(encoding="utf-8"))
    reg = VoiceRegistration(
        args.model_dir / "registration",
        args.voices_dir,
        str(runtime_manifest["model_fingerprint"]),
    )
    status = reg.status()
    if not status["available"]:
        print(f"ERROR: Voice registration unavailable: {status['reason']}", file=sys.stderr)
        return 1

    print(f"Encoding reference audio into fixed voice profile '{args.voice_name}'...")
    meta = reg.register(
        data=args.output_wav.read_bytes(),
        filename=args.output_wav.name,
        text=ref_text,
        name=args.voice_name,
        overwrite=True,
    )
    print(f"SUCCESS: Registered fixed voice '{meta['name']}' (codes shape: {meta['shape']}, sample_rate: {meta['sample_rate']} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
