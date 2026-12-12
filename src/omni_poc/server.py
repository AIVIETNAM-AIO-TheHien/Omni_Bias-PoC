"""Managed vLLM Core / vLLM-Omni subprocess lifecycle, health verification, and log diagnostics."""

from __future__ import annotations

import os
import platform
import re
import shutil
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
    primary_error_line: str | None = None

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
    launch_env: dict[str, str | None] | None = None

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
)

_WEIGHT_LOAD_PATTERNS = (
    re.compile(r"Model loading took\s+[0-9.]+\s+Gi?B(?: memory)? and\s+([0-9.]+)\s+seconds", re.IGNORECASE),
    re.compile(r"Loading model weights took\s+([0-9.]+)\s+s(?:ec(?:ond)?s?)?", re.IGNORECASE),
    re.compile(r"init engine .*? took\s+([0-9.]+)\s+seconds", re.IGNORECASE),
)

_STAGE_NAMES = ("stage_0_thinker", "stage_1_talker", "stage_2_code2wav")
_PROCESS_PREFIX = re.compile(r"^\((\w+)(?: pid=\d+)?\)\s*")
_STAGE_PROCESS = re.compile(r"StageEngineCoreProc_stage([012])(?:_replica\d+)?$")
_STAGE_TAG = re.compile(r"^\[stage[-_ ]?([012])\]\s*", re.IGNORECASE)
_ERROR_PREFIX = re.compile(r"^ERROR\s+(?:\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+)?(?:\[[^\]]+:\d+\]\s+)?")
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
_EXCEPTION_LINE = re.compile(
    r"^(?:\w+\.)*(?:\w*(?:Error|Exception|ExceptionGroup)|SystemExit)(?::|$)"
    r"|^vllm(?: serve)?: error:|^ninja: error:"
)
_STARTUP_WRAPPER = re.compile(
    r"StageEngineCoreProc (?:failed to start|died during|encountered a fatal error)"
    r"|(?:Orchestrator initialization|Engine core initialization) failed"
    r"|Orchestrator thread crashed"
    r"|timed out waiting for \w+ from StageEngineCoreProc",
    re.IGNORECASE,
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
            normalized_bin = os.path.normcase(bin_dir)
            path_parts = [part for part in path_parts if os.path.normcase(part) != normalized_bin]
            env["PATH"] = os.pathsep.join([bin_dir, *path_parts])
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

    matched_error_lines: list[str] = []
    exceptions: list[tuple[str, str | None, bool]] = []
    logged_errors: list[tuple[str, str | None, bool]] = []
    for raw_line in log_text.splitlines():
        line = _ANSI_ESCAPE.sub("", raw_line).strip()
        message = line
        process = _PROCESS_PREFIX.match(message)
        stage = None
        if process:
            stage = _STAGE_PROCESS.fullmatch(process[1])
            message = message[process.end() :]
        prefix = _ERROR_PREFIX.match(message)
        if prefix:
            message = message[prefix.end() :]
        stage_tag = _STAGE_TAG.match(message)
        if stage_tag:
            stage = stage or stage_tag
            message = message[stage_tag.end() :]

        exception = _EXCEPTION_LINE.match(message)
        oom = bool(exception or prefix or message.lower().startswith("cuda out of memory")) and any(
            pattern.search(message) for pattern in _OOM_PATTERNS
        )
        wrapper = _STARTUP_WRAPPER.search(message)
        if exception or prefix or oom or wrapper:
            matched_error_lines.append(line)
        if wrapper or message.startswith(("Traceback ", 'File "', "raise ")):
            continue
        stage_name = _STAGE_NAMES[int(stage[1])] if stage else None
        if exception or oom:
            exceptions.append((line, stage_name, oom))
        elif prefix:
            logged_errors.append((line, stage_name, False))

    # Prefer an explicit GPU memory failure, then the first exception behind launcher wrappers.
    # Take the stage from that same error so another worker's stage cannot be misattributed.
    candidates = exceptions or logged_errors
    first_error = candidates[0] if candidates else (None, None, False)
    primary_error_line, failed_stage, oom_detected = next(
        (error for error in exceptions if error[2]), first_error,
    )
    recent_errors = matched_error_lines[-10:]
    if primary_error_line and primary_error_line not in recent_errors:
        recent_errors = [primary_error_line, *recent_errors[-9:]]

    return StartupDiagnostics(
        oom_detected=oom_detected,
        failed_stage=failed_stage,
        weight_load_seconds=weight_load_s,
        matched_error_lines=recent_errors,
        primary_error_line=primary_error_line,
    )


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
        launch_env = {
            "virtual_env": env.get("VIRTUAL_ENV"),
            "path_head": env.get("PATH", "").partition(os.pathsep)[0] or None,
            "ninja_path": shutil.which("ninja", path=env.get("PATH", "")),
            "vllm_use_flashinfer_sampler": env.get("VLLM_USE_FLASHINFER_SAMPLER"),
        }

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
                diagnostics=StartupDiagnostics(False, None, None, [str(exc)], str(exc)).to_dict(),
                exit_code=None,
                error=f"Failed to launch server executable: {exc}",
                launch_env=launch_env,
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
                    error=f"Server process exited prematurely with code {ret}",
                    launch_env=launch_env,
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
                    launch_env=launch_env,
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
            launch_env=launch_env,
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
