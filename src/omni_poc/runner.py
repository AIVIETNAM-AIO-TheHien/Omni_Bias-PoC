"""End-to-end Mini PoC orchestrator shared by the CLI and the Colab notebook."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omni_poc.client import (
    CaseExecutionResult,
    create_openai_client,
    execute_case,
    execute_warmup,
)
from omni_poc.config import (
    BaselineConfig,
    TestCaseSpec,
    load_and_validate_omni_deploy_config,
    load_baseline_config,
    load_test_cases,
)
from omni_poc.fixtures import verify_fixtures
from omni_poc.hardware import (
    VramSampler,
    evaluate_hardware_gate,
    probe_hardware,
    query_primary_gpu_used_mib,
)
from omni_poc.reporting import (
    RunStore,
    default_run_id,
    export_comparison_artifacts,
    get_git_revision,
)
from omni_poc.server import ManagedVllmServer


def inspect_installed_versions(python_bin: str | None = None) -> dict[str, str | None]:
    """Query actual installed versions of key packages inside a target Python environment."""
    exe = python_bin or sys.executable
    packages = ("vllm", "vllm-omni", "torch", "transformers", "openai", "soundfile", "flashinfer-python", "ninja")
    script = (
        "import importlib.metadata as m, json, sys; "
        f"pkgs = {list(packages)!r}; "
        "out = {'python': sys.version.split()[0]}; "
        "\nfor p in pkgs:\n"
        "    try:\n        out[p] = m.version(p)\n"
        "    except m.PackageNotFoundError:\n        out[p] = None\n"
        "print(json.dumps(out))"
    )
    try:
        proc = subprocess.run([exe, "-c", script], capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass
    return dict.fromkeys(("python", *packages))


def _mark_unrun_cases(
    store: RunStore,
    cases: list[TestCaseSpec],
    backend_name: str,
    not_tested_reason: str,
) -> None:
    for case in cases:
        b_spec = case.backends[backend_name]
        if not b_spec.supported:
            result = CaseExecutionResult(
                case_id=case.id,
                case_name=case.name,
                backend=backend_name,
                status="UNSUPPORTED",
                required_output_modalities=list(case.required_output_modalities),
                request_sent=False,
                reason=b_spec.unsupported_reason,
                citation=b_spec.unsupported_citation,
            )
        else:
            result = CaseExecutionResult(
                case_id=case.id,
                case_name=case.name,
                backend=backend_name,
                status="NOT TESTED",
                required_output_modalities=list(case.required_output_modalities),
                request_sent=False,
                reason=not_tested_reason,
            )
        store.save_case_result(result)


def run_preflight(
    repo_root: Path,
    baseline_path: Path | None = None,
    test_cases_path: Path | None = None,
) -> dict[str, Any]:
    """Run all CPU-safe preflight checks: hardware, configs, deploy YAML, and fixture SHA-256."""
    cfg_path = baseline_path or (repo_root / "configs" / "baseline.yaml")
    tc_path = test_cases_path or (repo_root / "configs" / "test_cases.yaml")

    config = load_baseline_config(cfg_path)
    cases = load_test_cases(tc_path)
    omni_deploy_rel = config.backends["omni"].deploy_config
    omni_deploy = (
        load_and_validate_omni_deploy_config(repo_root / omni_deploy_rel)
        if omni_deploy_rel
        else None
    )

    fixture_checks = verify_fixtures(repo_root)
    fixtures_ok = all(item.ok for item in fixture_checks) and len(fixture_checks) >= 2
    snapshot = probe_hardware(repo_root)
    gate = evaluate_hardware_gate(config, snapshot)

    return {
        "git_sha": get_git_revision(repo_root),
        "model": asdict(config.model),
        "test_case_count": len(cases),
        "omni_deploy_valid": omni_deploy is not None,
        "fixtures_ok": fixtures_ok,
        "fixture_checks": [asdict(item) for item in fixture_checks],
        "hardware_gate": gate.to_dict(),
    }


def run_experiment(
    repo_root: Path,
    backends: tuple[str, ...] = ("core", "omni"),
    run_id: str | None = None,
    output_root: Path | None = None,
    model_path_override: str | None = None,
    weight_download_s: float | None = None,
    core_vllm_bin: str | None = None,
    omni_vllm_bin: str | None = None,
    core_python_bin: str | None = None,
    omni_python_bin: str | None = None,
    dry_run: bool = False,
    allow_non_l4: bool = False,
    extra_env_by_backend: dict[str, dict[str, str]] | None = None,
    command_override_by_backend: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Execute the sequential Core -> Omni Mini PoC and export a provenance-backed report."""
    config = load_baseline_config(repo_root / "configs" / "baseline.yaml")
    cases = load_test_cases(repo_root / "configs" / "test_cases.yaml")

    omni_deploy_rel = config.backends["omni"].deploy_config
    omni_deploy_cfg = (
        load_and_validate_omni_deploy_config(repo_root / omni_deploy_rel)
        if omni_deploy_rel
        else None
    )

    fixture_checks = verify_fixtures(repo_root)
    if not all(item.ok for item in fixture_checks):
        bad = [item.rel_path for item in fixture_checks if not item.ok]
        raise RuntimeError(f"Fixture integrity check failed for: {bad}")

    snapshot = probe_hardware(repo_root)
    gate = evaluate_hardware_gate(config, snapshot)

    actual_run_id = run_id or default_run_id()
    run_dir = (output_root or (repo_root / "results" / "runs")) / actual_run_id
    store = RunStore(run_dir)

    installed_versions = {
        "runner": inspect_installed_versions(sys.executable),
        "core": inspect_installed_versions(core_python_bin) if core_python_bin else None,
        "omni": inspect_installed_versions(omni_python_bin) if omni_python_bin else None,
    }

    manifest: dict[str, Any] = {
        "run_id": actual_run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_revision(repo_root),
        "dry_run": dry_run,
        "requested_backends": list(backends),
        "model": asdict(config.model),
        "model_path_override": model_path_override,
        "weight_download_s": weight_download_s,
        "installed_versions": installed_versions,
        "effective_configs": {
            "baseline": config.raw,
            "omni_deploy": omni_deploy_cfg,
        },
        "fixture_checks": [asdict(item) for item in fixture_checks],
        "hardware": snapshot.to_dict(),
        "hardware_gate": gate.to_dict(),
    }
    store.write_manifest(manifest)

    # Stop before launching any server if dry_run or non-L4 hardware gate blocks execution
    if dry_run:
        for backend_name in ("core", "omni"):
            _mark_unrun_cases(store, cases, backend_name, "dry_run: server launch skipped")
        json_path, md_path, report = export_comparison_artifacts(run_dir, config, cases)
        return {
            "run_dir": str(run_dir),
            "comparison_json": str(json_path),
            "comparison_md": str(md_path),
            "report": report,
            "executed_gpu": False,
        }

    if not gate.eligible and not allow_non_l4:
        gate_reason = "hardware_gate_blocked: " + "; ".join(gate.reasons)
        for backend_name in ("core", "omni"):
            _mark_unrun_cases(store, cases, backend_name, gate_reason)
        json_path, md_path, report = export_comparison_artifacts(run_dir, config, cases)
        return {
            "run_dir": str(run_dir),
            "comparison_json": str(json_path),
            "comparison_md": str(md_path),
            "report": report,
            "executed_gpu": False,
        }

    vllm_bins = {"core": core_vllm_bin, "omni": omni_vllm_bin}
    extra_envs = extra_env_by_backend or {}
    cmd_overrides = command_override_by_backend or {}

    for backend_name in ("core", "omni"):
        if backend_name not in backends:
            _mark_unrun_cases(store, cases, backend_name, f"Backend {backend_name!r} excluded by CLI selection")
            continue

        b_dir = store.backend_dir(backend_name)
        log_path = b_dir / "server.log"
        server = ManagedVllmServer(
            config=config,
            backend_name=backend_name,
            repo_root=repo_root,
            log_path=log_path,
            model_path_override=model_path_override,
            vllm_bin=vllm_bins.get(backend_name),
            extra_env=extra_envs.get(backend_name),
            command_override=cmd_overrides.get(backend_name),
        )

        try:
            startup = server.start_and_wait()
            store.write_backend_json(backend_name, "startup.json", startup.to_dict())

            if startup.status != "READY":
                diag = startup.diagnostics
                if diag.get("oom_detected"):
                    stage_tag = diag.get("failed_stage") or "unknown_stage"
                    reason = f"startup_oom ({stage_tag}): {startup.error}"
                else:
                    reason = f"startup_failed: {startup.error}"
                _mark_unrun_cases(store, cases, backend_name, reason)
                continue

            client = create_openai_client(
                host=config.backends[backend_name].host,
                port=config.backends[backend_name].port,
                timeout_s=config.runtime.request_timeout_s,
            )

            # Separate warm-up request
            warmup_sampler = VramSampler(
                interval_s=config.runtime.vram_sample_interval_s,
                baseline_mib=query_primary_gpu_used_mib(),
            )
            warmup_sampler.start()
            warmup_result = execute_warmup(client, config, backend_name)
            warmup_result["vram_summary"] = warmup_sampler.stop().to_dict()
            store.write_backend_json(backend_name, "warmup.json", warmup_result)

            # Execute each case and persist immediately
            outputs_dir = store.outputs_dir(backend_name)
            for case in cases:
                b_spec = case.backends[backend_name]
                if not b_spec.supported:
                    res = execute_case(client, config, case, backend_name, repo_root, outputs_dir=None)
                    store.save_case_result(res)
                    continue

                req_baseline = query_primary_gpu_used_mib()
                req_sampler = VramSampler(
                    interval_s=config.runtime.vram_sample_interval_s,
                    baseline_mib=req_baseline,
                )
                req_sampler.start()
                res = execute_case(client, config, case, backend_name, repo_root, outputs_dir=outputs_dir)
                req_vram = req_sampler.stop().to_dict()
                res_with_vram = CaseExecutionResult(**{**res.to_dict(), "vram_summary": req_vram})
                store.save_case_result(res_with_vram)
        finally:
            teardown = server.stop()
            store.write_backend_json(backend_name, "teardown.json", teardown.to_dict())

    json_path, md_path, report = export_comparison_artifacts(run_dir, config, cases)
    return {
        "run_dir": str(run_dir),
        "comparison_json": str(json_path),
        "comparison_md": str(md_path),
        "report": report,
        "executed_gpu": True,
    }
