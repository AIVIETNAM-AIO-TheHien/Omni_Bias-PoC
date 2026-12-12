"""Unified OpenAI-compatible multimodal client and response evaluator for Core and Omni."""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI

from omni_poc.config import BaselineConfig, TestCaseSpec
from omni_poc.fixtures import (
    WavInspection,
    canonical_json_sha256,
    encode_file_to_data_url,
    inspect_wav_bytes,
)


@dataclass(frozen=True)
class PreparedRequest:
    case_id: str
    backend: str
    input_order: tuple[str, ...]
    request_kwargs: dict[str, Any]
    messages_sha256: str
    payload_sha256: str
    fixture_hashes: dict[str, str]


@dataclass(frozen=True)
class ParsedResponse:
    choice_count: int
    text: str
    text_choice_indices: tuple[int, ...]
    audio_bytes: bytes | None
    audio_choice_indices: tuple[int, ...]
    audio_format: str | None
    audio_transcript: str | None
    usage: dict[str, Any] | None
    raw_choice_summary: list[dict[str, Any]]


@dataclass(frozen=True)
class CorrectnessEvaluation:
    label: str  # MATCH | PARTIAL | MISMATCH | NEEDS_LISTENING | N/A
    matched_groups: int
    total_groups: int
    missing_groups: list[list[str]]
    audio_listening_required: bool
    note: str


@dataclass(frozen=True)
class CaseExecutionResult:
    case_id: str
    case_name: str
    backend: str
    status: str  # PASS | FAIL | UNSUPPORTED | NOT TESTED
    required_output_modalities: list[str]
    request_sent: bool
    latency_s: float | None = None
    messages_sha256: str | None = None
    payload_sha256: str | None = None
    fixture_hashes: dict[str, str] = field(default_factory=dict)
    text_output: str | None = None
    text_output_path: str | None = None
    audio_output_path: str | None = None
    audio_inspection: dict[str, Any] | None = None
    audio_transcript: str | None = None
    choice_count: int | None = None
    usage: dict[str, Any] | None = None
    vram_summary: dict[str, Any] | None = None
    correctness: dict[str, Any] | None = None
    reason: str | None = None
    citation: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_chat_request_payload(
    config: BaselineConfig,
    case: TestCaseSpec,
    backend_name: str,
    repo_root: Path,
) -> PreparedRequest:
    """Build identical OpenAI chat completion payloads across backends, respecting fixed input order."""
    if backend_name not in case.backends:
        raise ValueError(f"Unknown backend {backend_name!r} for case {case.id}")

    backend_case = case.backends[backend_name]
    fixture_hashes: dict[str, str] = {}
    user_parts: list[dict[str, Any]] = []

    for modality in config.experiment.input_order:
        if modality == "audio" and case.audio_fixture:
            audio_path = repo_root / case.audio_fixture
            audio_url, audio_sha = encode_file_to_data_url(audio_path, "audio/wav")
            fixture_hashes[case.audio_fixture] = audio_sha
            user_parts.append({"type": "audio_url", "audio_url": {"url": audio_url}})
        elif modality == "image" and case.image_fixture:
            image_path = repo_root / case.image_fixture
            mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
            image_url, image_sha = encode_file_to_data_url(image_path, mime)
            fixture_hashes[case.image_fixture] = image_sha
            user_parts.append({"type": "image_url", "image_url": {"url": image_url}})
        elif modality == "text":
            user_parts.append({"type": "text", "text": case.prompt})

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": config.model.system_prompt}],
        },
        {
            "role": "user",
            "content": user_parts,
        },
    ]

    request_kwargs: dict[str, Any] = {
        "model": config.model.served_model_name,
        "messages": messages,
        "temperature": config.generation.temperature,
        "top_p": config.generation.top_p,
        "max_tokens": config.generation.max_tokens,
        "seed": config.generation.seed,
    }
    if backend_case.modalities is not None:
        request_kwargs["modalities"] = list(backend_case.modalities)

    return PreparedRequest(
        case_id=case.id,
        backend=backend_name,
        input_order=config.experiment.input_order,
        request_kwargs=request_kwargs,
        messages_sha256=canonical_json_sha256(messages),
        payload_sha256=canonical_json_sha256(request_kwargs),
        fixture_hashes=fixture_hashes,
    )


def build_warmup_request_payload(config: BaselineConfig, backend_name: str) -> dict[str, Any]:
    """Build the single text-only warm-up request payload recorded separately from measured cases."""
    payload: dict[str, Any] = {
        "model": config.model.served_model_name,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": config.model.system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": config.experiment.warmup_prompt}]},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": config.experiment.warmup_max_tokens,
        "seed": config.generation.seed,
    }
    if backend_name == "omni":
        payload["modalities"] = ["text"]
    return payload


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        return "\n".join(parts).strip()
    return ""


def parse_chat_completion_response(response: Any) -> ParsedResponse:
    """Scan ALL choices in a chat completion response to collect text and audio outputs.

    vLLM-Omni can return text in choices[0].message.content and audio in choices[1].message.audio.
    """
    choices = _get_field(response, "choices") or []
    text_parts: list[str] = []
    text_indices: list[int] = []
    audio_bytes: bytes | None = None
    audio_indices: list[int] = []
    audio_format: str | None = None
    audio_transcript: str | None = None
    raw_choice_summary: list[dict[str, Any]] = []

    for idx, choice in enumerate(choices):
        message = _get_field(choice, "message")
        content = _get_field(message, "content") if message is not None else None
        audio = _get_field(message, "audio") if message is not None else None

        extracted_text = _extract_text_from_content(content)
        has_audio = False
        if extracted_text:
            text_parts.append(extracted_text)
            text_indices.append(idx)

        if audio is not None:
            audio_b64 = _get_field(audio, "data")
            if isinstance(audio_b64, str) and audio_b64.strip():
                decoded = base64.b64decode(audio_b64)
                if audio_bytes is None:
                    audio_bytes = decoded
                audio_indices.append(idx)
                has_audio = True
            fmt = _get_field(audio, "format")
            if fmt and audio_format is None:
                audio_format = str(fmt)
            transcript = _get_field(audio, "transcript")
            if transcript and audio_transcript is None:
                audio_transcript = str(transcript).strip()

        raw_choice_summary.append(
            {
                "index": idx,
                "finish_reason": _get_field(choice, "finish_reason"),
                "has_text": bool(extracted_text),
                "text_length": len(extracted_text),
                "has_audio": has_audio,
            }
        )

    usage_raw = _get_field(response, "usage")
    usage: dict[str, Any] | None = None
    if isinstance(usage_raw, dict):
        usage = dict(usage_raw)
    elif usage_raw is not None and hasattr(usage_raw, "model_dump"):
        usage = usage_raw.model_dump()

    return ParsedResponse(
        choice_count=len(choices),
        text="\n".join(text_parts).strip(),
        text_choice_indices=tuple(text_indices),
        audio_bytes=audio_bytes,
        audio_choice_indices=tuple(audio_indices),
        audio_format=audio_format,
        audio_transcript=audio_transcript,
        usage=usage,
        raw_choice_summary=raw_choice_summary,
    )


def evaluate_correctness(
    case: TestCaseSpec,
    text_output: str | None,
    audio_transcript: str | None,
    audio_inspection: WavInspection | None,
) -> CorrectnessEvaluation:
    """Evaluate factual correctness separately from PASS/FAIL modality delivery."""
    needs_listening = "audio" in case.required_output_modalities
    candidate = " ".join(part for part in (text_output, audio_transcript) if part).strip().lower()

    if not case.expected_keywords:
        return CorrectnessEvaluation(
            label="NEEDS_LISTENING" if needs_listening else "N/A",
            matched_groups=0,
            total_groups=0,
            missing_groups=[],
            audio_listening_required=needs_listening,
            note="No automated keyword rubric defined.",
        )

    if not candidate:
        if needs_listening and audio_inspection and audio_inspection.valid_wav and audio_inspection.non_silent:
            return CorrectnessEvaluation(
                label="NEEDS_LISTENING",
                matched_groups=0,
                total_groups=len(case.expected_keywords),
                missing_groups=[list(g) for g in case.expected_keywords],
                audio_listening_required=True,
                note="Audio WAV decoded and non-silent; no accompanying text/transcript returned — human listening check required.",
            )
        return CorrectnessEvaluation(
            label="MISMATCH",
            matched_groups=0,
            total_groups=len(case.expected_keywords),
            missing_groups=[list(g) for g in case.expected_keywords],
            audio_listening_required=needs_listening,
            note="No text or transcript available to verify expected fixture facts.",
        )

    matched = 0
    missing: list[list[str]] = []
    for group in case.expected_keywords:
        if any(alias in candidate for alias in group):
            matched += 1
        else:
            missing.append(list(group))

    total = len(case.expected_keywords)
    if matched == total:
        label = "MATCH"
        note = "All expected fixture facts matched in returned text/transcript."
    elif matched > 0:
        label = "PARTIAL"
        note = f"Matched {matched}/{total} expected fact groups; missing: {missing}."
    else:
        label = "MISMATCH"
        note = f"Matched 0/{total} expected fact groups; missing: {missing}."

    if needs_listening:
        note += " Audio output still requires human listening verification to confirm intelligible speech."

    return CorrectnessEvaluation(
        label=label,
        matched_groups=matched,
        total_groups=total,
        missing_groups=missing,
        audio_listening_required=needs_listening,
        note=note,
    )


def create_openai_client(host: str, port: int, timeout_s: float) -> OpenAI:
    """Create an OpenAI SDK client targeting local 127.0.0.1 server without system proxy interference."""
    http_client = httpx.Client(timeout=timeout_s, trust_env=False)
    return OpenAI(
        base_url=f"http://{host}:{port}/v1",
        api_key="EMPTY",
        http_client=http_client,
        max_retries=0,
    )


def execute_warmup(
    client: OpenAI,
    config: BaselineConfig,
    backend_name: str,
) -> dict[str, Any]:
    payload = build_warmup_request_payload(config, backend_name)
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(**payload)
        elapsed = round(time.perf_counter() - start, 4)
        parsed = parse_chat_completion_response(response)
        return {
            "status": "PASS" if parsed.text else "FAIL",
            "latency_s": elapsed,
            "text_output": parsed.text,
            "choice_count": parsed.choice_count,
            "usage": parsed.usage,
            "error": None if parsed.text else "Warm-up returned empty text.",
        }
    except Exception as exc:  # noqa: BLE001
        elapsed = round(time.perf_counter() - start, 4)
        return {
            "status": "FAIL",
            "latency_s": elapsed,
            "text_output": None,
            "choice_count": None,
            "usage": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def execute_case(
    client: OpenAI,
    config: BaselineConfig,
    case: TestCaseSpec,
    backend_name: str,
    repo_root: Path,
    outputs_dir: Path | None = None,
) -> CaseExecutionResult:
    """Execute one measured test case against an active OpenAI-compatible vLLM server."""
    backend_case = case.backends[backend_name]
    if not backend_case.supported:
        return CaseExecutionResult(
            case_id=case.id,
            case_name=case.name,
            backend=backend_name,
            status="UNSUPPORTED",
            required_output_modalities=list(case.required_output_modalities),
            request_sent=False,
            correctness=asdict(
                CorrectnessEvaluation(
                    label="N/A",
                    matched_groups=0,
                    total_groups=len(case.expected_keywords),
                    missing_groups=[],
                    audio_listening_required=False,
                    note="Backend does not support this modality.",
                )
            ),
            reason=backend_case.unsupported_reason,
            citation=backend_case.unsupported_citation,
        )

    prepared = build_chat_request_payload(config, case, backend_name, repo_root)
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(**prepared.request_kwargs)
        latency_s = round(time.perf_counter() - start, 4)
    except Exception as exc:  # noqa: BLE001
        latency_s = round(time.perf_counter() - start, 4)
        return CaseExecutionResult(
            case_id=case.id,
            case_name=case.name,
            backend=backend_name,
            status="FAIL",
            required_output_modalities=list(case.required_output_modalities),
            request_sent=True,
            latency_s=latency_s,
            messages_sha256=prepared.messages_sha256,
            payload_sha256=prepared.payload_sha256,
            fixture_hashes=prepared.fixture_hashes,
            error=f"{type(exc).__name__}: {exc}",
            reason="Inference request raised an exception.",
        )

    parsed = parse_chat_completion_response(response)
    audio_inspection: WavInspection | None = None
    audio_rel_path: str | None = None
    text_rel_path: str | None = None

    if parsed.audio_bytes is not None:
        audio_inspection = inspect_wav_bytes(parsed.audio_bytes)
        if outputs_dir is not None:
            outputs_dir.mkdir(parents=True, exist_ok=True)
            wav_file = outputs_dir / f"{case.id}.wav"
            wav_file.write_bytes(parsed.audio_bytes)
            audio_rel_path = str(wav_file.relative_to(outputs_dir.parent))

    if parsed.text and outputs_dir is not None:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        txt_file = outputs_dir / f"{case.id}.txt"
        txt_file.write_text(parsed.text + "\n", encoding="utf-8")
        text_rel_path = str(txt_file.relative_to(outputs_dir.parent))

    missing_modalities: list[str] = []
    if "text" in case.required_output_modalities and not parsed.text:
        missing_modalities.append("text (empty or missing)")
    if "audio" in case.required_output_modalities:
        if parsed.audio_bytes is None:
            missing_modalities.append("audio (missing)")
        elif audio_inspection is None or not audio_inspection.valid_wav or not audio_inspection.non_silent:
            detail = audio_inspection.error if audio_inspection else "uninspected"
            missing_modalities.append(f"audio (invalid/silent: {detail})")

    status = "PASS" if not missing_modalities else "FAIL"
    reason = None if status == "PASS" else f"Missing or invalid required output: {', '.join(missing_modalities)}"
    correctness = evaluate_correctness(case, parsed.text or None, parsed.audio_transcript, audio_inspection)

    return CaseExecutionResult(
        case_id=case.id,
        case_name=case.name,
        backend=backend_name,
        status=status,
        required_output_modalities=list(case.required_output_modalities),
        request_sent=True,
        latency_s=latency_s,
        messages_sha256=prepared.messages_sha256,
        payload_sha256=prepared.payload_sha256,
        fixture_hashes=prepared.fixture_hashes,
        text_output=parsed.text or None,
        text_output_path=text_rel_path,
        audio_output_path=audio_rel_path,
        audio_inspection=asdict(audio_inspection) if audio_inspection is not None else None,
        audio_transcript=parsed.audio_transcript,
        choice_count=parsed.choice_count,
        usage=parsed.usage,
        correctness=asdict(correctness),
        reason=reason,
        error=reason if status == "FAIL" else None,
    )
