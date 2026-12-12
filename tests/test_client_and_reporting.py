"""Tests for OpenAI client parsing (multi-choice text+audio), scoring, and provenance reporting."""

from __future__ import annotations

import base64
import http.server
import json
import socketserver
import threading
from pathlib import Path
from typing import Any

import pytest

from omni_poc.client import (
    create_openai_client,
    execute_case,
    parse_chat_completion_response,
)
from omni_poc.config import load_baseline_config, load_test_cases
from omni_poc.reporting import (
    RunStore,
    build_comparison_report,
    export_comparison_artifacts,
    validate_provenance,
)
from omni_poc.runner import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_wav_b64() -> str:
    return base64.b64encode((REPO_ROOT / "fixtures" / "sample_speech.wav").read_bytes()).decode("ascii")


def test_parse_omni_multi_choice_text_and_audio():
    wav_b64 = _sample_wav_b64()
    fake_response = {
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Header is SIGNAL 42 and code is amber seven."}},
            {"index": 1, "finish_reason": "stop", "message": {"role": "assistant", "content": None, "audio": {"data": wav_b64, "format": "wav"}}},
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
    }
    parsed = parse_chat_completion_response(fake_response)
    assert parsed.choice_count == 2
    assert "SIGNAL 42" in parsed.text
    assert parsed.text_choice_indices == (0,)
    assert parsed.audio_bytes is not None
    assert parsed.audio_choice_indices == (1,)
    assert parsed.audio_format == "wav"


def test_live_mock_openai_server_executes_tc01_and_tc06(work_dir: Path):
    cfg = load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml")
    cases = load_test_cases(REPO_ROOT / "configs" / "test_cases.yaml")
    wav_b64 = _sample_wav_b64()

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            modalities = body.get("modalities")
            if modalities == ["text", "audio"]:
                resp = {
                    "id": "chatcmpl-tc06",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "The image header is SIGNAL 42 and the audio code is amber seven.",
                            },
                        },
                        {
                            "index": 1,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "audio": {"id": "audio-1", "data": wav_b64, "expires_at": 1799999999, "transcript": "SIGNAL 42 amber seven"},
                            },
                        },
                    ],
                }
            elif modalities == ["audio"]:
                # Simulate missing audio to verify FAIL status
                resp = {
                    "id": "chatcmpl-tc05-bad",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Text only, no audio"}}
                    ],
                }
            else:
                resp = {
                    "id": "chatcmpl-text",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "17 plus 25 is 42, and blue is a primary color."}}
                    ],
                }

            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with socketserver.TCPServer(("127.0.0.1", 0), MockHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            client = create_openai_client("127.0.0.1", port, timeout_s=10.0)
            tc01 = next(c for c in cases if c.id == "TC01")
            tc05 = next(c for c in cases if c.id == "TC05")
            tc06 = next(c for c in cases if c.id == "TC06")

            res_tc01 = execute_case(client, cfg, tc01, "core", REPO_ROOT, outputs_dir=work_dir / "core" / "outputs")
            assert res_tc01.status == "PASS"
            assert res_tc01.correctness["label"] == "MATCH"

            res_tc05_core = execute_case(client, cfg, tc05, "core", REPO_ROOT)
            assert res_tc05_core.status == "UNSUPPORTED"
            assert res_tc05_core.request_sent is False
            assert res_tc05_core.citation

            res_tc05_omni = execute_case(client, cfg, tc05, "omni", REPO_ROOT, outputs_dir=work_dir / "omni" / "outputs")
            assert res_tc05_omni.status == "FAIL"
            assert "audio (missing)" in (res_tc05_omni.reason or "")

            res_tc06_omni = execute_case(client, cfg, tc06, "omni", REPO_ROOT, outputs_dir=work_dir / "omni" / "outputs")
            assert res_tc06_omni.status == "PASS"
            assert res_tc06_omni.audio_inspection["valid_wav"] is True
            assert res_tc06_omni.audio_inspection["non_silent"] is True
            assert res_tc06_omni.correctness["label"] == "MATCH"
            assert res_tc06_omni.correctness["audio_listening_required"] is True
            assert (work_dir / "omni" / "outputs" / "TC06.wav").is_file()
            assert (work_dir / "omni" / "outputs" / "TC06.txt").is_file()
        finally:
            httpd.shutdown()


def test_provenance_validation_rejects_missing_manifest(work_dir: Path):
    cfg = load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml")
    cases = load_test_cases(REPO_ROOT / "configs" / "test_cases.yaml")
    with pytest.raises(FileNotFoundError):
        build_comparison_report(work_dir / "no-such-run", cfg, cases)

    with pytest.raises(ValueError):
        validate_provenance({"run_id": "x"})


def test_runner_exports_blocked_report_when_hardware_is_not_l4(work_dir: Path):
    outcome = run_experiment(
        repo_root=REPO_ROOT,
        run_id="cpu-guard-test",
        output_root=work_dir,
        dry_run=False,
    )
    assert outcome["executed_gpu"] is False
    md = Path(outcome["comparison_md"]).read_text(encoding="utf-8")
    assert "12-Cell Modality Comparison Matrix" in md
    assert "**UNSUPPORTED**" in md
    assert "**NOT TESTED**" in md
    assert "**PASS**" not in md  # Never fabricate PASS when GPU execution did not happen

    report = json.loads(Path(outcome["comparison_json"]).read_text(encoding="utf-8"))
    assert len(report["matrix"]) == 6
    all_statuses = {row[b]["status"] for row in report["matrix"] for b in ("core", "omni")}
    assert all_statuses == {"UNSUPPORTED", "NOT TESTED"}
    tc05_row = next(r for r in report["matrix"] if r["case_id"] == "TC05")
    assert tc05_row["core"]["status"] == "UNSUPPORTED"
    assert tc05_row["omni"]["status"] == "NOT TESTED"
