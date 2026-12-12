#!/usr/bin/env python3
"""Generate deterministic image fixture and update fixtures/manifest.json.

The speech WAV fixture (`fixtures/sample_speech.wav`) is committed directly in
Git so Linux/Colab environments do not depend on OS-specific TTS engines.
Run with `--regenerate-audio-windows` on Windows to re-synthesize it via SAPI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import struct
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "fixtures"
IMAGE_PATH = FIXTURES_DIR / "sample_scene.png"
AUDIO_PATH = FIXTURES_DIR / "sample_speech.wav"
MANIFEST_PATH = FIXTURES_DIR / "manifest.json"

SPOKEN_TRANSCRIPT = "The secret audio code is amber seven."
IMAGE_HEADER_TEXT = "SIGNAL 42"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for candidate in candidates:
        font_path = Path(candidate)
        if font_path.is_file():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def generate_image(path: Path) -> dict[str, object]:
    width, height = 640, 480
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Top header band with high-contrast text
    draw.rectangle([(0, 0), (width, 96)], fill=(24, 24, 28))
    font = _load_font(54)
    bbox = draw.textbbox((0, 0), IMAGE_HEADER_TEXT, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text(
        ((width - text_w) // 2, (96 - text_h) // 2 - 4),
        IMAGE_HEADER_TEXT,
        fill=(255, 255, 255),
        font=font,
    )

    # Left: large red circle
    draw.ellipse([(60, 140), (240, 320)], fill=(220, 38, 38), outline=(127, 29, 29), width=4)

    # Right: large blue square
    draw.rectangle([(400, 140), (580, 320)], fill=(37, 99, 235), outline=(30, 58, 138), width=4)

    # Bottom-center: large green triangle
    draw.polygon(
        [(320, 290), (225, 445), (415, 445)],
        fill=(22, 163, 74),
        outline=(20, 83, 45),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=False)
    return {
        "width": width,
        "height": height,
        "mode": img.mode,
        "expected_attributes": {
            "header_text": IMAGE_HEADER_TEXT,
            "shapes": ["red circle", "blue square", "green triangle"],
        },
    }


def generate_speech_windows(path: Path) -> None:
    if platform.system() != "Windows":
        raise RuntimeError("Windows SAPI TTS synthesis requires Windows.")
    path.parent.mkdir(parents=True, exist_ok=True)
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoice('Microsoft Zira Desktop'); "
        "$s.Rate = -1; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$s.SetOutputToWaveFile('{str(path)}', $fmt); "
        f"$s.Speak('{SPOKEN_TRANSCRIPT}'); "
        "$s.SetOutputToNull(); $s.Dispose();"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        check=True,
    )


def inspect_wav(path: Path) -> dict[str, object]:
    with wave.open(str(path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")
    sample_count = len(raw) // 2
    samples = struct.unpack(f"<{sample_count}h", raw) if sample_count else ()
    rms = math.sqrt(sum(s * s for s in samples) / sample_count) / 32768.0 if sample_count else 0.0
    duration_s = nframes / float(framerate) if framerate else 0.0
    return {
        "channels": nchannels,
        "sample_width_bytes": sampwidth,
        "sample_rate_hz": framerate,
        "num_frames": nframes,
        "duration_s": round(duration_s, 3),
        "rms_normalized": round(rms, 5),
        "transcript": SPOKEN_TRANSCRIPT,
    }


def build_manifest(image_meta: dict[str, object], audio_meta: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "fixtures": {
            "fixtures/sample_scene.png": {
                "kind": "image",
                "mime_type": "image/png",
                "size_bytes": IMAGE_PATH.stat().st_size,
                "sha256": sha256_file(IMAGE_PATH),
                "source": "Synthetic deterministic PNG generated by scripts/generate_fixtures.py (Pillow)",
                "metadata": image_meta,
            },
            "fixtures/sample_speech.wav": {
                "kind": "audio",
                "mime_type": "audio/wav",
                "size_bytes": AUDIO_PATH.stat().st_size,
                "sha256": sha256_file(AUDIO_PATH),
                "source": "Synthetic 16 kHz mono 16-bit PCM WAV via Windows SAPI (Microsoft Zira Desktop, Rate=-1)",
                "metadata": audio_meta,
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate PoC fixtures and manifest.")
    parser.add_argument(
        "--regenerate-audio-windows",
        action="store_true",
        help="Re-synthesize fixtures/sample_speech.wav using Windows SAPI.",
    )
    args = parser.parse_args()

    image_meta = generate_image(IMAGE_PATH)
    if args.regenerate_audio_windows or not AUDIO_PATH.is_file():
        generate_speech_windows(AUDIO_PATH)

    audio_meta = inspect_wav(AUDIO_PATH)
    manifest = build_manifest(image_meta, audio_meta)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {IMAGE_PATH.relative_to(REPO_ROOT)}, {AUDIO_PATH.relative_to(REPO_ROOT)}, {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
