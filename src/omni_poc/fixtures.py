"""Fixture integrity checks, media encoding, deterministic hashing, and WAV inspection."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FixtureCheckResult:
    rel_path: str
    exists: bool
    expected_sha256: str
    actual_sha256: str | None
    size_bytes: int | None
    ok: bool
    error: str | None = None


@dataclass(frozen=True)
class WavInspection:
    valid_wav: bool
    channels: int | None = None
    sample_width_bytes: int | None = None
    sample_rate_hz: int | None = None
    num_frames: int | None = None
    duration_s: float | None = None
    rms_normalized: float | None = None
    non_silent: bool = False
    byte_length: int = 0
    sha256: str | None = None
    error: str | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def load_fixture_manifest(repo_root: Path) -> dict[str, Any]:
    manifest_path = repo_root / "fixtures" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Fixture manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def verify_fixtures(repo_root: Path) -> list[FixtureCheckResult]:
    manifest = load_fixture_manifest(repo_root)
    fixtures = manifest.get("fixtures", {})
    results: list[FixtureCheckResult] = []
    for rel_path, entry in fixtures.items():
        expected_sha = str(entry["sha256"])
        full_path = repo_root / rel_path
        if not full_path.is_file():
            results.append(
                FixtureCheckResult(
                    rel_path=rel_path,
                    exists=False,
                    expected_sha256=expected_sha,
                    actual_sha256=None,
                    size_bytes=None,
                    ok=False,
                    error="Missing fixture file",
                )
            )
            continue
        actual_sha = sha256_file(full_path)
        size = full_path.stat().st_size
        ok = actual_sha == expected_sha
        results.append(
            FixtureCheckResult(
                rel_path=rel_path,
                exists=True,
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
                size_bytes=size,
                ok=ok,
                error=None if ok else f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}",
            )
        )
    return results


def encode_file_to_data_url(path: Path, mime_type: str) -> tuple[str, str]:
    """Return (data_url, sha256_hex) for a local media file."""
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime_type};base64,{b64}", sha256_bytes(raw)


def inspect_wav_bytes(data: bytes, min_rms: float = 0.001, min_duration_s: float = 0.1) -> WavInspection:
    """Validate that raw bytes form a decodable, non-silent PCM WAV audio clip."""
    if not data:
        return WavInspection(valid_wav=False, byte_length=0, error="Empty audio payload")

    digest = sha256_bytes(data)
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            frames = wf.readframes(nframes)
    except (wave.Error, EOFError, ValueError) as exc:
        return WavInspection(
            valid_wav=False,
            byte_length=len(data),
            sha256=digest,
            error=f"Invalid WAV container: {exc}",
        )

    if framerate <= 0 or nframes <= 0 or nchannels <= 0:
        return WavInspection(
            valid_wav=False,
            channels=nchannels,
            sample_width_bytes=sampwidth,
            sample_rate_hz=framerate,
            num_frames=nframes,
            duration_s=0.0,
            byte_length=len(data),
            sha256=digest,
            error="WAV has zero duration or invalid audio parameters",
        )

    duration_s = nframes / float(framerate)
    rms = _compute_pcm_rms(frames, sampwidth)
    non_silent = duration_s >= min_duration_s and (rms is not None and rms >= min_rms)
    return WavInspection(
        valid_wav=True,
        channels=nchannels,
        sample_width_bytes=sampwidth,
        sample_rate_hz=framerate,
        num_frames=nframes,
        duration_s=round(duration_s, 3),
        rms_normalized=round(rms, 5) if rms is not None else None,
        non_silent=non_silent,
        byte_length=len(data),
        sha256=digest,
        error=None if non_silent else "WAV decoded but appears silent or shorter than threshold",
    )


def _compute_pcm_rms(frames: bytes, sampwidth: int) -> float | None:
    if not frames:
        return 0.0
    if sampwidth == 2:
        count = len(frames) // 2
        if count == 0:
            return 0.0
        samples = struct.unpack(f"<{count}h", frames[: count * 2])
        return math.sqrt(sum(s * s for s in samples) / count) / 32768.0
    if sampwidth == 1:
        count = len(frames)
        samples = [b - 128 for b in frames]
        return math.sqrt(sum(s * s for s in samples) / count) / 128.0
    if sampwidth == 4:
        count = len(frames) // 4
        if count == 0:
            return 0.0
        samples = struct.unpack(f"<{count}i", frames[: count * 4])
        return math.sqrt(sum(s * s for s in samples) / count) / 2147483648.0
    return None
