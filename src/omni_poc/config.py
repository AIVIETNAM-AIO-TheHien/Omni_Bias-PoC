"""Configuration schemas and loaders for the Qwen2.5-Omni-3B Mini PoC."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelProfile:
    profile: str
    repo_id: str
    revision: str
    served_model_name: str
    estimated_weights_gb: float
    estimated_wheels_gb: float
    system_prompt: str
    system_prompt_source: str


@dataclass(frozen=True)
class RuntimeConfig:
    required_os: str
    required_gpu_substring: str
    min_vram_mib: int
    min_free_disk_gb: float
    min_ram_gb: float
    vram_sample_interval_s: float
    vram_release_tolerance_mib: int
    vram_release_timeout_s: float
    port_close_timeout_s: float
    startup_timeout_s: float
    request_timeout_s: float
    health_poll_interval_s: float


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float
    top_p: float
    max_tokens: int
    seed: int


@dataclass(frozen=True)
class BackendConfig:
    name: str
    label: str
    package_versions: dict[str, str]
    architecture: str
    registry_url: str
    host: str
    port: int
    dtype: str
    supports_audio_output: bool
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    gpu_memory_utilization: float | None = None
    enforce_eager: bool = True
    trust_remote_code: bool = True
    deploy_config: str | None = None
    extra_cli_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    schema_version: str
    input_order: tuple[str, ...]
    warmup_prompt: str
    warmup_max_tokens: int


@dataclass(frozen=True)
class BaselineConfig:
    experiment: ExperimentConfig
    model: ModelProfile
    runtime: RuntimeConfig
    generation: GenerationConfig
    backends: dict[str, BackendConfig]
    raw: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class BackendCaseSpec:
    supported: bool
    modalities: tuple[str, ...] | None = None
    unsupported_reason: str | None = None
    unsupported_citation: str | None = None


@dataclass(frozen=True)
class TestCaseSpec:
    id: str
    name: str
    input_modalities: tuple[str, ...]
    required_output_modalities: tuple[str, ...]
    prompt: str
    expected_keywords: tuple[tuple[str, ...], ...]
    backends: dict[str, BackendCaseSpec]
    image_fixture: str | None = None
    audio_fixture: str | None = None


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_baseline_config(path: Path) -> BaselineConfig:
    raw = _load_yaml(path)

    exp_raw = raw["experiment"]
    experiment = ExperimentConfig(
        name=str(exp_raw["name"]),
        schema_version=str(exp_raw["schema_version"]),
        input_order=tuple(str(item) for item in exp_raw["input_order"]),
        warmup_prompt=str(exp_raw["warmup_prompt"]),
        warmup_max_tokens=int(exp_raw["warmup_max_tokens"]),
    )

    model_raw = raw["model"]
    model = ModelProfile(
        profile=str(model_raw["profile"]),
        repo_id=str(model_raw["repo_id"]),
        revision=str(model_raw["revision"]),
        served_model_name=str(model_raw["served_model_name"]),
        estimated_weights_gb=float(model_raw["estimated_weights_gb"]),
        estimated_wheels_gb=float(model_raw["estimated_wheels_gb"]),
        system_prompt=str(model_raw["system_prompt"]).strip(),
        system_prompt_source=str(model_raw["system_prompt_source"]),
    )

    rt_raw = raw["runtime"]
    runtime = RuntimeConfig(
        required_os=str(rt_raw["required_os"]),
        required_gpu_substring=str(rt_raw["required_gpu_substring"]),
        min_vram_mib=int(rt_raw["min_vram_mib"]),
        min_free_disk_gb=float(rt_raw["min_free_disk_gb"]),
        min_ram_gb=float(rt_raw["min_ram_gb"]),
        vram_sample_interval_s=float(rt_raw["vram_sample_interval_s"]),
        vram_release_tolerance_mib=int(rt_raw["vram_release_tolerance_mib"]),
        vram_release_timeout_s=float(rt_raw["vram_release_timeout_s"]),
        port_close_timeout_s=float(rt_raw["port_close_timeout_s"]),
        startup_timeout_s=float(rt_raw["startup_timeout_s"]),
        request_timeout_s=float(rt_raw["request_timeout_s"]),
        health_poll_interval_s=float(rt_raw["health_poll_interval_s"]),
    )

    gen_raw = raw["generation"]
    generation = GenerationConfig(
        temperature=float(gen_raw["temperature"]),
        top_p=float(gen_raw["top_p"]),
        max_tokens=int(gen_raw["max_tokens"]),
        seed=int(gen_raw["seed"]),
    )

    backends: dict[str, BackendConfig] = {}
    for name, b_raw in raw["backends"].items():
        host = str(b_raw["host"])
        if host != "127.0.0.1":
            raise ValueError(f"Backend {name!r} must bind 127.0.0.1 for local-only serving, got {host!r}")
        backends[name] = BackendConfig(
            name=name,
            label=str(b_raw["label"]),
            package_versions={str(k): str(v) for k, v in b_raw["package_versions"].items()},
            architecture=str(b_raw["architecture"]),
            registry_url=str(b_raw["registry_url"]),
            host=host,
            port=int(b_raw["port"]),
            dtype=str(b_raw["dtype"]),
            supports_audio_output=bool(b_raw["supports_audio_output"]),
            max_model_len=int(b_raw["max_model_len"]) if b_raw.get("max_model_len") is not None else None,
            max_num_seqs=int(b_raw["max_num_seqs"]) if b_raw.get("max_num_seqs") is not None else None,
            gpu_memory_utilization=(
                float(b_raw["gpu_memory_utilization"])
                if b_raw.get("gpu_memory_utilization") is not None
                else None
            ),
            enforce_eager=bool(b_raw.get("enforce_eager", True)),
            trust_remote_code=bool(b_raw.get("trust_remote_code", True)),
            deploy_config=str(b_raw["deploy_config"]) if b_raw.get("deploy_config") else None,
            extra_cli_args=tuple(str(arg) for arg in b_raw.get("extra_cli_args", ())),
        )

    return BaselineConfig(
        experiment=experiment,
        model=model,
        runtime=runtime,
        generation=generation,
        backends=backends,
        raw=raw,
    )


def load_test_cases(path: Path) -> list[TestCaseSpec]:
    raw = _load_yaml(path)
    cases_raw = raw.get("test_cases")
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ValueError(f"Expected non-empty 'test_cases' list in {path}")

    cases: list[TestCaseSpec] = []
    seen_ids: set[str] = set()
    for item in cases_raw:
        case_id = str(item["id"])
        if case_id in seen_ids:
            raise ValueError(f"Duplicate test case id: {case_id}")
        seen_ids.add(case_id)

        backends: dict[str, BackendCaseSpec] = {}
        for backend_name, b_spec in item["backends"].items():
            supported = bool(b_spec["supported"])
            modalities_raw = b_spec.get("modalities")
            modalities = tuple(str(m) for m in modalities_raw) if modalities_raw is not None else None
            reason = str(b_spec["unsupported_reason"]).strip() if b_spec.get("unsupported_reason") else None
            citation = str(b_spec["unsupported_citation"]).strip() if b_spec.get("unsupported_citation") else None
            if not supported and (not reason or not citation):
                raise ValueError(
                    f"{case_id} ({backend_name}) marked unsupported without both unsupported_reason and unsupported_citation"
                )
            backends[backend_name] = BackendCaseSpec(
                supported=supported,
                modalities=modalities,
                unsupported_reason=reason,
                unsupported_citation=citation,
            )

        expected_keywords = tuple(
            tuple(str(alias).lower() for alias in group) for group in item.get("expected_keywords", ())
        )
        cases.append(
            TestCaseSpec(
                id=case_id,
                name=str(item["name"]),
                input_modalities=tuple(str(m) for m in item["input_modalities"]),
                required_output_modalities=tuple(str(m) for m in item["required_output_modalities"]),
                prompt=str(item["prompt"]).strip(),
                expected_keywords=expected_keywords,
                backends=backends,
                image_fixture=str(item["image_fixture"]) if item.get("image_fixture") else None,
                audio_fixture=str(item["audio_fixture"]) if item.get("audio_fixture") else None,
            )
        )
    return cases


def load_and_validate_omni_deploy_config(path: Path) -> dict[str, Any]:
    """Load and validate the single-GPU vLLM-Omni 0.32.0 deploy YAML."""
    data = _load_yaml(path)
    stages = data.get("stages")
    if not isinstance(stages, list) or len(stages) != 3:
        raise ValueError(f"Expected 3 stages (0, 1, 2) in {path}, got {len(stages) if isinstance(stages, list) else type(stages)}")

    stage_ids = [int(stage["stage_id"]) for stage in stages]
    if stage_ids != [0, 1, 2]:
        raise ValueError(f"Expected stage_ids [0, 1, 2] in {path}, got {stage_ids}")

    total_util = 0.0
    for stage in stages:
        devices = str(stage.get("devices", ""))
        if devices != "0":
            raise ValueError(f"Single-GPU deploy config {path} must pin stage {stage['stage_id']} to devices='0', got {devices!r}")
        util = float(stage.get("gpu_memory_utilization", 0.0))
        if not (0.0 < util < 1.0):
            raise ValueError(f"Invalid gpu_memory_utilization={util} for stage {stage['stage_id']}")
        total_util += util

    if total_util >= 1.0:
        raise ValueError(
            f"Combined single-GPU gpu_memory_utilization across stages must be < 1.0, got {total_util:.2f}"
        )

    stage2 = stages[2]
    if stage2.get("enable_flashinfer_autotune") is not False:
        raise ValueError("Stage 2 (code2wav) must set enable_flashinfer_autotune: false on shared cuda:0")
    if stage2.get("enforce_eager") is not True:
        raise ValueError("Stage 2 (code2wav) must set enforce_eager: true")

    return data
