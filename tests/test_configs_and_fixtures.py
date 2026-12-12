"""Tests for baseline YAML, 6 test cases, single-GPU Omni deploy YAML, fixtures, and payload hashing."""

from __future__ import annotations

from pathlib import Path

import pytest

from omni_poc.client import build_chat_request_payload
from omni_poc.config import (
    load_and_validate_omni_deploy_config,
    load_baseline_config,
    load_test_cases,
)
from omni_poc.fixtures import inspect_wav_bytes, verify_fixtures

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_baseline_config_pins_expected_versions_and_loopback():
    cfg = load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml")
    assert cfg.model.repo_id == "Qwen/Qwen2.5-Omni-3B"
    assert len(cfg.model.revision) == 40
    assert cfg.backends["core"].package_versions == {"vllm": "0.32.0"}
    assert cfg.backends["omni"].package_versions == {"vllm": "0.32.0", "vllm-omni": "0.32.0"}
    assert cfg.backends["core"].host == "127.0.0.1"
    assert cfg.backends["omni"].host == "127.0.0.1"
    assert cfg.backends["core"].port != cfg.backends["omni"].port
    assert (
        cfg.model.system_prompt
        == "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
        "capable of perceiving auditory and visual inputs, as well as generating text and speech."
    )


def test_single_l4_omni_deploy_yaml_places_all_stages_on_gpu0():
    deploy = load_and_validate_omni_deploy_config(REPO_ROOT / "configs" / "omni_single_l4.yaml")
    stages = deploy["stages"]
    assert [s["stage_id"] for s in stages] == [0, 1, 2]
    assert all(str(s["devices"]) == "0" for s in stages)
    total_util = sum(float(s["gpu_memory_utilization"]) for s in stages)
    assert 0.5 < total_util < 1.0
    assert stages[2]["enable_flashinfer_autotune"] is False
    assert stages[2]["enforce_eager"] is True


def test_fixtures_exist_match_sha256_and_wav_is_valid_speech():
    checks = verify_fixtures(REPO_ROOT)
    assert len(checks) == 2
    assert all(c.ok for c in checks), checks

    wav_bytes = (REPO_ROOT / "fixtures" / "sample_speech.wav").read_bytes()
    wav_info = inspect_wav_bytes(wav_bytes)
    assert wav_info.valid_wav is True
    assert wav_info.non_silent is True
    assert wav_info.sample_rate_hz == 16000
    assert wav_info.duration_s is not None and wav_info.duration_s > 1.0


def test_six_test_cases_and_identical_payloads_across_core_and_omni():
    cfg = load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml")
    cases = load_test_cases(REPO_ROOT / "configs" / "test_cases.yaml")
    assert [c.id for c in cases] == ["TC01", "TC02", "TC03", "TC04", "TC05", "TC06"]

    # TC05 and TC06 must be UNSUPPORTED on Core with explicit citations
    for tc in cases:
        if tc.id in ("TC05", "TC06"):
            assert tc.backends["core"].supported is False
            assert tc.backends["core"].unsupported_reason
            assert tc.backends["core"].unsupported_citation
            assert tc.backends["omni"].supported is True
        else:
            assert tc.backends["core"].supported is True
            assert tc.backends["omni"].supported is True
            p_core = build_chat_request_payload(cfg, tc, "core", REPO_ROOT)
            p_omni = build_chat_request_payload(cfg, tc, "omni", REPO_ROOT)
            # Identical messages and fixture hashes; only Omni carries `modalities`
            assert p_core.messages_sha256 == p_omni.messages_sha256
            assert p_core.fixture_hashes == p_omni.fixture_hashes
            assert "modalities" not in p_core.request_kwargs
            assert p_omni.request_kwargs["modalities"] == ["text"]

    # Verify fixed input ordering on TC04 & TC06: audio -> image -> text
    for tc_id in ("TC04", "TC06"):
        tc = next(c for c in cases if c.id == tc_id)
        prep = build_chat_request_payload(cfg, tc, "omni", REPO_ROOT)
        user_content = prep.request_kwargs["messages"][1]["content"]
        assert [part["type"] for part in user_content] == ["audio_url", "image_url", "text"]
        assert len(prep.fixture_hashes) == 2

    # TC05 requests audio, TC06 requests text + audio
    tc05 = next(c for c in cases if c.id == "TC05")
    tc06 = next(c for c in cases if c.id == "TC06")
    assert build_chat_request_payload(cfg, tc05, "omni", REPO_ROOT).request_kwargs["modalities"] == ["audio"]
    assert build_chat_request_payload(cfg, tc06, "omni", REPO_ROOT).request_kwargs["modalities"] == ["text", "audio"]
