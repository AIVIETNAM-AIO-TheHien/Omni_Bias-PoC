"""Hardware preflight probes, L4 runtime gate, and background GPU VRAM sampling."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

from omni_poc.config import BaselineConfig


@dataclass(frozen=True)
class GpuSnapshot:
    index: int
    name: str
    memory_total_mib: int
    memory_used_mib: int
    memory_free_mib: int
    driver_version: str


@dataclass(frozen=True)
class HardwareSnapshot:
    os_name: str
    os_release: str
    python_version: str
    cpu_count: int
    ram_total_gb: float
    ram_available_gb: float
    disk_path: str
    disk_free_gb: float
    disk_total_gb: float
    gpus: tuple[GpuSnapshot, ...]
    nvidia_smi_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "os_release": self.os_release,
            "python_version": self.python_version,
            "cpu_count": self.cpu_count,
            "ram_total_gb": self.ram_total_gb,
            "ram_available_gb": self.ram_available_gb,
            "disk_path": self.disk_path,
            "disk_free_gb": self.disk_free_gb,
            "disk_total_gb": self.disk_total_gb,
            "gpus": [asdict(g) for g in self.gpus],
            "nvidia_smi_error": self.nvidia_smi_error,
        }


@dataclass(frozen=True)
class HardwareGateResult:
    eligible: bool
    reasons: tuple[str, ...]
    snapshot: HardwareSnapshot
    estimated_download_gb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "reasons": list(self.reasons),
            "estimated_download_gb": self.estimated_download_gb,
            "snapshot": self.snapshot.to_dict(),
        }


@dataclass(frozen=True)
class VramWindowSummary:
    sample_interval_s: float
    sample_count: int
    baseline_mib: int | None
    peak_used_mib: int | None
    min_used_mib: int | None
    last_used_mib: int | None
    delta_peak_mib: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_nvidia_gpus() -> tuple[tuple[GpuSnapshot, ...], str | None]:
    """Query local NVIDIA GPUs via nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return (), "nvidia-smi not found on PATH"

    cmd = [
        nvidia_smi,
        "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return (), f"nvidia-smi failed: {exc}"

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        return (), f"nvidia-smi returned non-zero: {err}"

    gpus: list[GpuSnapshot] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            gpus.append(
                GpuSnapshot(
                    index=int(parts[0]),
                    name=parts[1],
                    memory_total_mib=int(float(parts[2])),
                    memory_used_mib=int(float(parts[3])),
                    memory_free_mib=int(float(parts[4])),
                    driver_version=parts[5],
                )
            )
        except ValueError:
            continue
    if not gpus:
        return (), "nvidia-smi returned no parseable GPU rows"
    return tuple(gpus), None


def probe_hardware(disk_path: Path | None = None) -> HardwareSnapshot:
    target_path = (disk_path or Path.cwd()).resolve()
    vmem = psutil.virtual_memory()
    disk = shutil.disk_usage(str(target_path))
    gpus, err = query_nvidia_gpus()
    return HardwareSnapshot(
        os_name=platform.system(),
        os_release=platform.release(),
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_total_gb=round(vmem.total / (1024**3), 2),
        ram_available_gb=round(vmem.available / (1024**3), 2),
        disk_path=str(target_path),
        disk_free_gb=round(disk.free / (1024**3), 2),
        disk_total_gb=round(disk.total / (1024**3), 2),
        gpus=gpus,
        nvidia_smi_error=err,
    )


def evaluate_hardware_gate(config: BaselineConfig, snapshot: HardwareSnapshot) -> HardwareGateResult:
    """Enforce the Colab L4 guard before downloading weights or launching vLLM."""
    rt = config.runtime
    reasons: list[str] = []

    if snapshot.os_name.lower() != rt.required_os.lower():
        reasons.append(
            f"Unsupported OS: detected {snapshot.os_name}, required {rt.required_os} (vLLM/vLLM-Omni require Linux)."
        )

    if not snapshot.gpus:
        reasons.append(
            f"No NVIDIA GPU detected ({snapshot.nvidia_smi_error or 'unknown error'}); required NVIDIA {rt.required_gpu_substring}."
        )
    else:
        primary = snapshot.gpus[0]
        if rt.required_gpu_substring.lower() not in primary.name.lower():
            reasons.append(
                f"GPU mismatch: detected '{primary.name}' ({primary.memory_total_mib} MiB), "
                f"required '{rt.required_gpu_substring}' (>= {rt.min_vram_mib} MiB)."
            )
        elif primary.memory_total_mib < rt.min_vram_mib:
            reasons.append(
                f"Insufficient VRAM: detected {primary.memory_total_mib} MiB, required >= {rt.min_vram_mib} MiB."
            )

    if snapshot.ram_total_gb < rt.min_ram_gb:
        reasons.append(
            f"Insufficient system RAM: detected {snapshot.ram_total_gb:.2f} GiB, required >= {rt.min_ram_gb:.2f} GiB."
        )

    if snapshot.disk_free_gb < rt.min_free_disk_gb:
        reasons.append(
            f"Insufficient free disk at {snapshot.disk_path}: detected {snapshot.disk_free_gb:.2f} GiB, "
            f"required >= {rt.min_free_disk_gb:.2f} GiB."
        )

    est_download = round(config.model.estimated_weights_gb + config.model.estimated_wheels_gb, 2)
    return HardwareGateResult(
        eligible=len(reasons) == 0,
        reasons=tuple(reasons),
        snapshot=snapshot,
        estimated_download_gb=est_download,
    )


def query_primary_gpu_used_mib(gpu_index: int = 0) -> int | None:
    gpus, _ = query_nvidia_gpus()
    for gpu in gpus:
        if gpu.index == gpu_index:
            return gpu.memory_used_mib
    return gpus[0].memory_used_mib if gpus else None


@dataclass
class VramSampler:
    """Periodic GPU VRAM sampler for startup and per-request peak measurement."""

    interval_s: float = 0.5
    baseline_mib: int | None = None
    probe_fn: Callable[[], int | None] = query_primary_gpu_used_mib
    _samples: list[int] = field(default_factory=list, init=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def start(self) -> None:
        self._stop_event.clear()
        self._samples.clear()
        self._record_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _record_once(self) -> None:
        value = self.probe_fn()
        if value is not None:
            with self._lock:
                self._samples.append(int(value))

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            self._record_once()

    def stop(self) -> VramWindowSummary:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 3))
            self._thread = None
        self._record_once()
        with self._lock:
            samples = list(self._samples)

        if not samples:
            return VramWindowSummary(
                sample_interval_s=self.interval_s,
                sample_count=0,
                baseline_mib=self.baseline_mib,
                peak_used_mib=None,
                min_used_mib=None,
                last_used_mib=None,
                delta_peak_mib=None,
            )

        peak = max(samples)
        delta = (peak - self.baseline_mib) if self.baseline_mib is not None else None
        return VramWindowSummary(
            sample_interval_s=self.interval_s,
            sample_count=len(samples),
            baseline_mib=self.baseline_mib,
            peak_used_mib=peak,
            min_used_mib=min(samples),
            last_used_mib=samples[-1],
            delta_peak_mib=delta,
        )


def wait_for_vram_release(
    baseline_mib: int | None,
    tolerance_mib: int,
    timeout_s: float,
    poll_interval_s: float = 1.0,
    probe_fn: Callable[[], int | None] = query_primary_gpu_used_mib,
) -> dict[str, Any]:
    """Wait until GPU VRAM returns within tolerance_mib of baseline_mib."""
    if baseline_mib is None:
        return {
            "checked": False,
            "released": None,
            "baseline_mib": None,
            "observed_mib": probe_fn(),
            "tolerance_mib": tolerance_mib,
            "waited_s": 0.0,
        }

    start = time.monotonic()
    last_val: int | None = None
    while True:
        last_val = probe_fn()
        elapsed = time.monotonic() - start
        if last_val is not None and last_val <= baseline_mib + tolerance_mib:
            return {
                "checked": True,
                "released": True,
                "baseline_mib": baseline_mib,
                "observed_mib": last_val,
                "tolerance_mib": tolerance_mib,
                "waited_s": round(elapsed, 3),
            }
        if elapsed >= timeout_s:
            return {
                "checked": True,
                "released": False,
                "baseline_mib": baseline_mib,
                "observed_mib": last_val,
                "tolerance_mib": tolerance_mib,
                "waited_s": round(elapsed, 3),
            }
        time.sleep(min(poll_interval_s, max(0.05, timeout_s - elapsed)))
