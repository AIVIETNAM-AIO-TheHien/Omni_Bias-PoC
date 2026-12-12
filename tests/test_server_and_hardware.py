"""Tests for server launch commands, startup OOM stage diagnostics, VRAM sampling, and L4 gate."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from omni_poc.config import load_baseline_config
from omni_poc.hardware import (
    GpuSnapshot,
    HardwareSnapshot,
    VramSampler,
    evaluate_hardware_gate,
    wait_for_vram_release,
)
from omni_poc.runner import run_experiment
from omni_poc.server import build_launch_command, build_server_env, parse_startup_diagnostics

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_launch_commands_for_core_and_omni():
    cfg = load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml")
    core_cmd = build_launch_command(cfg, "core", REPO_ROOT, vllm_bin="/env/core/bin/vllm")
    omni_cmd = build_launch_command(cfg, "omni", REPO_ROOT, vllm_bin="/env/omni/bin/vllm")

    assert core_cmd[:3] == ["/env/core/bin/vllm", "serve", "Qwen/Qwen2.5-Omni-3B"]
    assert "--omni" not in core_cmd
    assert "--host" in core_cmd and "127.0.0.1" in core_cmd
    assert "--port" in core_cmd and "8001" in core_cmd

    assert omni_cmd[:4] == ["/env/omni/bin/vllm", "serve", "Qwen/Qwen2.5-Omni-3B", "--omni"]
    assert "--deploy-config" in omni_cmd
    assert omni_cmd[omni_cmd.index("--deploy-config") + 1].endswith("omni_single_l4.yaml")
    assert "--port" in omni_cmd and "8002" in omni_cmd


def test_build_server_env_prepends_venv_bin_to_path():
    env = build_server_env(["/content/envs/vllm-omni/bin/vllm", "serve", "model"], {"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    assert env["PATH"].startswith("/content/envs/vllm-omni/bin") or env["PATH"].startswith("\\content\\envs\\vllm-omni\\bin")
    assert env["VIRTUAL_ENV"].replace("\\", "/") == "/content/envs/vllm-omni"
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"


def test_build_server_env_moves_target_venv_ahead_of_other_venvs(monkeypatch):
    core_bin = str(Path("/content/envs/vllm-core/bin"))
    omni_bin = str(Path("/content/envs/vllm-omni/bin"))
    monkeypatch.setenv("PATH", os.pathsep.join([core_bin, omni_bin, "/usr/bin"]))
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)

    env = build_server_env([str(Path(omni_bin) / "vllm"), "serve", "model"])

    assert env["PATH"].split(os.pathsep) == [omni_bin, core_bin, "/usr/bin"]
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"


def test_parse_startup_diagnostics_detects_stage0_file_not_found():
    worker = (
        "\x1b[0;36m(StageEngineCoreProc_stage0_replica0 pid=8030)\x1b[0;0m "
        "\x1b[31mERROR\x1b[0m 12-12 09:09:36 [stage_engine_core_proc.py:331]"
    )
    log = (
        f"{worker} StageEngineCoreProc failed to start.\n"
        f"{worker} FileNotFoundError: [Errno 2] No such file or directory: 'ninja'\n"
        + "RuntimeError: Engine core initialization failed. See root cause above.\n" * 12
        + "RuntimeError: Orchestrator initialization failed: Engine core initialization failed.\n"
    )
    diag = parse_startup_diagnostics(log)
    assert diag.oom_detected is False
    assert diag.failed_stage == "stage_0_thinker"
    assert diag.primary_error_line.endswith("FileNotFoundError: [Errno 2] No such file or directory: 'ninja'")
    assert "\x1b" not in diag.primary_error_line
    assert diag.primary_error_line in diag.matched_error_lines


def test_startup_error_stage_requires_stage_evidence_on_failure_line():
    diag = parse_startup_diagnostics(
        "INFO [stage_1] Initializing talker engine\n"
        "torch.OutOfMemoryError: CUDA out of memory on cuda:0\n"
        "INFO [stage_2] Stopping code2wav engine\n"
    )

    assert diag.oom_detected is True
    assert diag.failed_stage is None
    assert diag.primary_error_line == "torch.OutOfMemoryError: CUDA out of memory on cuda:0"


def test_oom_uses_the_stage_of_the_oom_error():
    diag = parse_startup_diagnostics(
        "ERROR [stage_0] RuntimeError: unrelated initialization error\n"
        "ERROR [stage_1] torch.OutOfMemoryError: CUDA out of memory on cuda:0\n"
    )

    assert diag.oom_detected is True
    assert diag.failed_stage == "stage_1_talker"


def test_parse_startup_diagnostics_detects_oom_stage_and_weight_load_time():
    sample_log = """
INFO 04-12 10:00:01 [stage_0] Initializing thinker engine on cuda:0
INFO 04-12 10:00:15 [model_runner] Model loading took 6.12 GiB memory and 11.45 seconds
INFO 04-12 10:00:18 [stage_1] Initializing talker engine on cuda:0
ERROR 04-12 10:00:25 [stage_1] torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.50 GiB.
RuntimeError: Free memory on device (2.10/22.49 GiB) on startup is less than desired GPU memory utilization (0.22, 4.95 GiB).
"""
    diag = parse_startup_diagnostics(sample_log)
    assert diag.oom_detected is True
    assert diag.failed_stage == "stage_1_talker"
    assert diag.weight_load_seconds == 11.45
    assert len(diag.matched_error_lines) >= 2


def test_hardware_gate_blocks_rtx3050_and_t4_and_allows_linux_l4():
    cfg = load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml")

    win_3050 = HardwareSnapshot(
        os_name="Windows",
        os_release="11",
        python_version="3.11.9",
        cpu_count=12,
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        disk_path="E:\\",
        disk_free_gb=100.0,
        disk_total_gb=500.0,
        gpus=(GpuSnapshot(0, "NVIDIA GeForce RTX 3050 6GB Laptop GPU", 6144, 200, 5944, "581.29"),),
    )
    res_win = evaluate_hardware_gate(cfg, win_3050)
    assert res_win.eligible is False
    assert any("Unsupported OS" in r for r in res_win.reasons)
    assert any("GPU mismatch" in r for r in res_win.reasons)

    linux_t4 = HardwareSnapshot(
        os_name="Linux",
        os_release="6.1",
        python_version="3.12.4",
        cpu_count=8,
        ram_total_gb=51.0,
        ram_available_gb=48.0,
        disk_path="/content",
        disk_free_gb=80.0,
        disk_total_gb=120.0,
        gpus=(GpuSnapshot(0, "Tesla T4", 15360, 0, 15360, "550.54"),),
    )
    res_t4 = evaluate_hardware_gate(cfg, linux_t4)
    assert res_t4.eligible is False
    assert any("GPU mismatch" in r for r in res_t4.reasons)

    linux_l4 = HardwareSnapshot(
        os_name="Linux",
        os_release="6.1",
        python_version="3.12.4",
        cpu_count=12,
        ram_total_gb=53.0,
        ram_available_gb=50.0,
        disk_path="/content",
        disk_free_gb=110.0,
        disk_total_gb=200.0,
        gpus=(GpuSnapshot(0, "NVIDIA L4", 23034, 120, 22914, "550.54"),),
    )
    res_l4 = evaluate_hardware_gate(cfg, linux_l4)
    assert res_l4.eligible is True
    assert res_l4.reasons == ()


def test_vram_sampler_and_release_wait():
    readings = iter([500, 4200, 12800, 11900])
    sampler = VramSampler(interval_s=0.01, baseline_mib=500, probe_fn=lambda: next(readings, 11900))
    sampler.start()
    summary = sampler.stop()
    assert summary.sample_count >= 2
    assert summary.peak_used_mib is not None and summary.peak_used_mib >= 500

    release_readings = iter([9500, 2100, 620])
    rel = wait_for_vram_release(
        baseline_mib=500,
        tolerance_mib=500,
        timeout_s=2.0,
        poll_interval_s=0.01,
        probe_fn=lambda: next(release_readings, 620),
    )
    assert rel["checked"] is True
    assert rel["released"] is True
    assert rel["observed_mib"] == 620


def test_runner_records_omni_startup_oom_and_marks_unsent_cases_not_tested(work_dir: Path):
    """Simulate a server process crashing with CUDA OOM at stage 1 (talker) and verify diagnostics + report."""
    crash_script = (
        "import sys; "
        "print('Initializing stage 0 thinker'); "
        "print('Initializing stage 1 talker'); "
        "print('ERROR [stage_1] torch.OutOfMemoryError: CUDA out of memory on cuda:0', file=sys.stderr); "
        "sys.exit(1)"
    )
    outcome = run_experiment(
        repo_root=REPO_ROOT,
        backends=("omni",),
        run_id="sim-omni-oom",
        output_root=work_dir,
        allow_non_l4=True,
        extra_env_by_backend={"omni": {"VLLM_USE_FLASHINFER_SAMPLER": "0"}},
        command_override_by_backend={"omni": [sys.executable, "-c", crash_script]},
    )
    run_dir = Path(outcome["run_dir"])
    startup = (run_dir / "omni" / "startup.json").read_text(encoding="utf-8")
    assert '"status": "FAIL"' in startup
    assert '"oom_detected": true' in startup
    assert '"failed_stage": "stage_1_talker"' in startup
    assert '"vllm_use_flashinfer_sampler": "0"' in startup
    assert (run_dir / "omni" / "server.log").is_file()

    md = Path(outcome["comparison_md"]).read_text(encoding="utf-8")
    assert "OOM (stage_1_talker)" in md
    assert "torch.OutOfMemoryError: CUDA out of memory on cuda:0" in md
    assert "`omni/server.log`" in md
    assert "NOT TESTED" in md
