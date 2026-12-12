"""Managed vLLM Core / vLLM-Omni subprocess lifecycle, health verification, and log diagnostics."""

from __future__ import annotations

import os
import platform
import re
import signal
import socket
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil

from omni_poc.config import BackendConfig, BaselineConfig
from omni_poc.hardware import (
    VramSampler,
    query_primary_gpu_used_mib,
    wait_for_vram_release,
)


@dataclass(frozen=True)
class StartupDiagnostics:
    oom_detected: bool
    failed_stage: str | None
    weight_load_seconds: float | None
    matched_error_lines: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ServerStartupRecord:
    backend: str
    status: str  # READY | FAIL
    command: list[str]
    log_path: str
    launch_to_ready_s: float
    models_verified: bool
    available_models: list[str]
    vram_summary: dict[str, Any]
    diagnostics: dict[str, Any]
    exit_code: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ServerTeardownRecord:
    stopped: bool
    remaining_child_pids: list[int]
    port_closed: bool
    vram_release: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_OOM_PATTERNS = (
    re.compile(r"cuda out of memory", re.IGNORECASE),
    re.compile(r"OutOfMemoryError", re.IGNORECASE),
    re.compile(r"less than desired GPU memory utilization", re.IGNORECASE),
    re.compile(r"No available memory for the cache blocks", re.IGNORECASE),
    re.compile(r"not enough memory", re.IGNORECASE),
)

_WEIGHT_LOAD_PATTERNS = (
    re.compile(r"Model loading took\s+[0-9.]+\s+Gi?B(?: memory)? and\s+([0-9.]+)\s+seconds", re.IGNORECASE),
    re.compile(r"Loading model weights took\s+([0-9.]+)\s+s(?:ec(?:ond)?s?)?", re.IGNORECASE),
    re.compile(r"init engine .*? took\s+([0-9.]+)\s+seconds", re.IGNORECASE),
)

_STAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stage_2_code2wav", re.compile(r"(stage[-_\s:=]*2|code2wav)", re.IGNORECASE)),
    ("stage_1_talker", re.compile(r"(stage[-_\s:=]*1|talker)", re.IGNORECASE)),
    ("stage_0_thinker", re.compile(r"(stage[-_\s:=]*0|thinker)", re.IGNORECASE)),
)


def build_server_env(command: list[str], extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment, activating the target venv's bin/ directory on PATH."""
    env = os.environ.copy()
    if command:
        exe_path = Path(command[0])
        if exe_path.parent != Path(".") and str(exe_path.parent):
            bin_dir = str(exe_path.parent)
            existing_path = env.get("PATH", "")
            path_parts = existing_path.split(os.pathsep) if existing_path else []
            if bin_dir not in path_parts:
                env["PATH"] = f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir
            if exe_path.parent.name in ("bin", "Scripts"):
                env["VIRTUAL_ENV"] = str(exe_path.parent.parent)
    # Default to PyTorch native top-k/top-p sampler unless explicitly overridden,
    # avoiding FlashInfer JIT C++/CUDA compilation failures on Colab L4.
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if extra_env:
        env.update(extra_env)
    return env


def parse_startup_diagnostics(log_text: str) -> StartupDiagnostics:
    """Inspect vLLM / vLLM-Omni server logs for weight-load time, CUDA OOM, and failing stage."""
    weight_load_s: float | None = None
    for pat in _WEIGHT_LOAD_PATTERNS:
        matches = pat.findall(log_text)
        if matches:
            try:
                weight_load_s = round(sum(float(m) for m in matches), 4)
                break
            except ValueError:
                pass

    lines = log_text.splitlines()
    matched_error_lines: list[str] = []
    oom_detected = False
    oom_line_indices: list[int] = []
    for idx, line in enumerate(lines):
        if any(p.search(line) for p in _OOM_PATTERNS):
            oom_detected = True
            oom_line_indices.append(idx)
            matched_error_lines.append(line.strip())
        elif (
            "Traceback (most recent call last):" in line
            or "RuntimeError:" in line
            or "ValueError:" in line
            or "FileNotFoundError:" in line
            or "StageEngineCoreProc failed to start" in line
        ):
            matched_error_lines.append(line.strip())

    # Search near the error/OOM window first, then fallback to the full tail of the log
    failed_stage: str | None = None
    if oom_line_indices:
        last_idx = oom_line_indices[-1]
        window_text = "\n".join(lines[max(0, last_idx - 25) : min(len(lines), last_idx + 10)])
        failed_stage = _detect_stage_in_text(window_text)
    if failed_stage is None and matched_error_lines:
        tail_text = "\n".join(lines[-80:])
        failed_stage = _detect_stage_in_text(tail_text)

    return StartupDiagnostics(
        oom_detected=oom_detected,
        failed_stage=failed_stage,
        weight_load_seconds=weight_load_s,
        matched_error_lines=matched_error_lines[-10:],
    )


def _detect_stage_in_text(text: str) -> str | None:
    # Prefer the last mentioned stage near the failure so we catch the stage actively initializing
    best_stage: str | None = None
    best_pos = -1
    for stage_name, pattern in _STAGE_PATTERNS:
        for match in pattern.finditer(text):
            if match.start() >= best_pos:
                best_pos = match.start()
                best_stage = stage_name
    return best_stage


def build_launch_command(
    config: BaselineConfig,
    backend_name: str,
    repo_root: Path,
    model_path_override: str | None = None,
    vllm_bin: str | None = None,
) -> list[str]:
    """Construct exact `vllm serve` CLI command for Core or Omni from baseline config."""
    if backend_name not in config.backends:
        raise ValueError(f"Unknown backend: {backend_name}")

    backend: BackendConfig = config.backends[backend_name]
    executable = vllm_bin or "vllm"
    model_arg = model_path_override or config.model.repo_id

    cmd: list[str] = [executable, "serve", model_arg]
    if backend_name == "omni":
        cmd.append("--omni")

    cmd.extend(
        [
            "--host",
            backend.host,
            "--port",
            str(backend.port),
            "--served-model-name",
            config.model.served_model_name,
        ]
    )

    if backend_name == "core":
        cmd.extend(["--dtype", backend.dtype])
        if backend.max_model_len is not None:
            cmd.extend(["--max-model-len", str(backend.max_model_len)])
        if backend.max_num_seqs is not None:
            cmd.extend(["--max-num-seqs", str(backend.max_num_seqs)])
        if backend.gpu_memory_utilization is not None:
            cmd.extend(["--gpu-memory-utilization", str(backend.gpu_memory_utilization)])
        if backend.enforce_eager:
            cmd.append("--enforce-eager")
        if backend.trust_remote_code:
            cmd.append("--trust-remote-code")
    elif backend_name == "omni":
        if backend.deploy_config:
            deploy_path = (repo_root / backend.deploy_config).resolve()
            cmd.extend(["--deploy-config", str(deploy_path)])

    cmd.extend(backend.extra_cli_args)
    return cmd


def is_port_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        return sock.connect_ex((host, port)) == 0


def wait_for_port_closed(host: str, port: int, timeout_s: float, poll_interval_s: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not is_port_open(host, port):
            return True
        time.sleep(poll_interval_s)
    return not is_port_open(host, port)


def check_server_ready(host: str, port: int, expected_model: str, timeout_s: float = 5.0) -> tuple[bool, list[str], str | None]:
    """Check /health and verify expected_model is listed in /v1/models."""
    base = f"http://{host}:{port}"
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as http:
            health = http.get(f"{base}/health")
            if health.status_code != 200:
                return False, [], f"/health returned HTTP {health.status_code}"
            models_resp = http.get(f"{base}/v1/models")
            if models_resp.status_code != 200:
                return False, [], f"/v1/models returned HTTP {models_resp.status_code}"
            payload = models_resp.json()
            ids = [str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]
            if expected_model not in ids:
                return False, ids, f"Expected model {expected_model!r} not in /v1/models: {ids}"
            return True, ids, None
    except Exception as exc:  # noqa: BLE001
        return False, [], f"{type(exc).__name__}: {exc}"


class ManagedVllmServer:
    """Launch, monitor, verify, and cleanly terminate a vLLM Core or vLLM-Omni server process group."""

    def __init__(
        self,
        config: BaselineConfig,
        backend_name: str,
        repo_root: Path,
        log_path: Path,
        model_path_override: str | None = None,
        vllm_bin: str | None = None,
        extra_env: dict[str, str] | None = None,
        command_override: list[str] | None = None,
    ) -> None:
        self.config = config
        self.backend_name = backend_name
        self.backend = config.backends[backend_name]
        self.repo_root = repo_root
        self.log_path = log_path
        self.command = command_override or build_launch_command(
            config=config,
            backend_name=backend_name,
            repo_root=repo_root,
            model_path_override=model_path_override,
            vllm_bin=vllm_bin,
        )
        self.extra_env = extra_env or {}
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None
        self.baseline_vram_mib: int | None = None

    def start_and_wait(self) -> ServerStartupRecord:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_vram_mib = query_primary_gpu_used_mib()
        sampler = VramSampler(
            interval_s=self.config.runtime.vram_sample_interval_s,
            baseline_mib=self.baseline_vram_mib,
        )
        sampler.start()

        env = build_server_env(self.command, self.extra_env)

        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.repo_root),
            "env": env,
            "stdout": None,
            "stderr": subprocess.STDOUT,
        }
        if platform.system() == "Windows":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        self._log_file = self.log_path.open("wb")
        popen_kwargs["stdout"] = self._log_file

        start_t = time.perf_counter()
        try:
            self._proc = subprocess.Popen(self.command, **popen_kwargs)
        except OSError as exc:
            elapsed = round(time.perf_counter() - start_t, 4)
            vram_summary = sampler.stop()
            self._close_log_file()
            return ServerStartupRecord(
                backend=self.backend_name,
                status="FAIL",
                command=self.command,
                log_path=str(self.log_path),
                launch_to_ready_s=elapsed,
                models_verified=False,
                available_models=[],
                vram_summary=vram_summary.to_dict(),
                diagnostics=StartupDiagnostics(False, None, None, [str(exc)]).to_dict(),
                exit_code=None,
                error=f"Failed to launch server executable: {exc}",
            )

        deadline = time.monotonic() + self.config.runtime.startup_timeout_s
        last_probe_err: str | None = None
        available_models: list[str] = []

        while time.monotonic() < deadline:
            ret = self._proc.poll()
            if ret is not None:
                elapsed = round(time.perf_counter() - start_t, 4)
                vram_summary = sampler.stop()
                self._flush_log_file()
                diag = parse_startup_diagnostics(self._read_log_safe())
                return ServerStartupRecord(
                    backend=self.backend_name,
                    status="FAIL",
                    command=self.command,
                    log_path=str(self.log_path),
                    launch_to_ready_s=elapsed,
                    models_verified=False,
                    available_models=available_models,
                    vram_summary=vram_summary.to_dict(),
                    diagnostics=diag.to_dict(),
                    exit_code=ret,
                    error=f"Server process exited prematurely with code {ret}"
                    + (f" (CUDA OOM at {diag.failed_stage or 'unknown stage'})" if diag.oom_detected else ""),
                )

            ready, models, err = check_server_ready(
                self.backend.host,
                self.backend.port,
                self.config.model.served_model_name,
            )
            if models:
                available_models = models
            if ready:
                elapsed = round(time.perf_counter() - start_t, 4)
                vram_summary = sampler.stop()
                self._flush_log_file()
                diag = parse_startup_diagnostics(self._read_log_safe())
                return ServerStartupRecord(
                    backend=self.backend_name,
                    status="READY",
                    command=self.command,
                    log_path=str(self.log_path),
                    launch_to_ready_s=elapsed,
                    models_verified=True,
                    available_models=available_models,
                    vram_summary=vram_summary.to_dict(),
                    diagnostics=diag.to_dict(),
                    exit_code=None,
                    error=None,
                )
            last_probe_err = err
            time.sleep(self.config.runtime.health_poll_interval_s)

        elapsed = round(time.perf_counter() - start_t, 4)
        vram_summary = sampler.stop()
        self._flush_log_file()
        diag = parse_startup_diagnostics(self._read_log_safe())
        return ServerStartupRecord(
            backend=self.backend_name,
            status="FAIL",
            command=self.command,
            log_path=str(self.log_path),
            launch_to_ready_s=elapsed,
            models_verified=False,
            available_models=available_models,
            vram_summary=vram_summary.to_dict(),
            diagnostics=diag.to_dict(),
            exit_code=self._proc.poll(),
            error=f"Startup timed out after {self.config.runtime.startup_timeout_s}s; last probe: {last_probe_err}",
        )

    def stop(self) -> ServerTeardownRecord:
        """Terminate spawned server process group, verify workers exited, port closed, and VRAM released."""
        remaining_pids: list[int] = []
        if self._proc is not None:
            pid = self._proc.pid
            children: list[psutil.Process] = []
            try:
                parent = psutil.Process(pid)
                children = parent.children(recursive=True)
            except psutil.NoSuchProcess:
                parent = None

            # Step 1: graceful group/process termination
            if platform.system() != "Windows":
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    self._proc.terminate()
            else:
                try:
                    self._proc.terminate()
                except OSError:
                    pass
                for child in children:
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass

            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass

            # Step 2: force kill any survivors in the process group / tree
            survivors: list[psutil.Process] = []
            for proc_candidate in ([parent] if parent else []) + children:
                try:
                    if proc_candidate.is_running() and proc_candidate.status() != psutil.STATUS_ZOMBIE:
                        survivors.append(proc_candidate)
                except psutil.NoSuchProcess:
                    pass

            if survivors:
                if platform.system() != "Windows":
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                for proc_candidate in survivors:
                    try:
                        proc_candidate.kill()
                    except psutil.NoSuchProcess:
                        pass
                _, still_alive = psutil.wait_procs(survivors, timeout=10)
                remaining_pids = [p.pid for p in still_alive]

            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if self._proc.pid not in remaining_pids:
                    remaining_pids.append(self._proc.pid)

            self._proc = None

        self._close_log_file()
        port_closed = wait_for_port_closed(
            self.backend.host,
            self.backend.port,
            timeout_s=self.config.runtime.port_close_timeout_s,
        )
        vram_release = wait_for_vram_release(
            baseline_mib=self.baseline_vram_mib,
            tolerance_mib=self.config.runtime.vram_release_tolerance_mib,
            timeout_s=self.config.runtime.vram_release_timeout_s,
        )
        return ServerTeardownRecord(
            stopped=len(remaining_pids) == 0,
            remaining_child_pids=remaining_pids,
            port_closed=port_closed,
            vram_release=vram_release,
        )

    def _flush_log_file(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.flush()
            except ValueError:
                pass

    def _close_log_file(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.flush()
                self._log_file.close()
            except ValueError:
                pass
            self._log_file = None

    def _read_log_safe(self) -> str:
        if not self.log_path.is_file():
            return ""
        return self.log_path.read_text(encoding="utf-8", errors="replace")
