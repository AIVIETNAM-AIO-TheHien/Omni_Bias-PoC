#!/usr/bin/env python3
"""Preflight CLI: verify hardware, L4 guard, configs, Omni deploy YAML, fixtures, and payloads."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from omni_poc.client import build_chat_request_payload
from omni_poc.config import load_baseline_config, load_test_cases
from omni_poc.runner import run_preflight
from omni_poc.server import build_launch_command


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Mini PoC preflight checks (hardware, fixtures, configs, payloads)."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Exit 0 if configs and fixtures are valid even when hardware is not Colab L4.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print full machine-readable JSON preflight output.",
    )
    args = parser.parse_args()

    result = run_preflight(REPO_ROOT)
    config = load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml")
    cases = load_test_cases(REPO_ROOT / "configs" / "test_cases.yaml")

    payload_hashes: list[dict[str, object]] = []
    for case in cases:
        row: dict[str, object] = {"case_id": case.id}
        for backend in ("core", "omni"):
            if case.backends[backend].supported:
                prep = build_chat_request_payload(config, case, backend, REPO_ROOT)
                row[backend] = {
                    "messages_sha256": prep.messages_sha256[:16],
                    "payload_sha256": prep.payload_sha256[:16],
                    "modalities": prep.request_kwargs.get("modalities"),
                }
            else:
                row[backend] = {"status": "UNSUPPORTED"}
        payload_hashes.append(row)

    result["payload_preview"] = payload_hashes
    result["launch_commands"] = {
        "core": build_launch_command(config, "core", REPO_ROOT),
        "omni": build_launch_command(config, "omni", REPO_ROOT),
    }

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        gate = result["hardware_gate"]
        hw = gate["snapshot"]
        gpus = hw["gpus"]
        gpu_summary = (
            f"{gpus[0]['name']} ({gpus[0]['memory_free_mib']}/{gpus[0]['memory_total_mib']} MiB free, driver {gpus[0]['driver_version']})"
            if gpus
            else f"None ({hw['nvidia_smi_error']})"
        )
        print("=== Omni Inference Mini PoC Preflight ===")
        print(f"Git SHA           : {result['git_sha']}")
        print(f"Model             : {config.model.repo_id} @ {config.model.revision}")
        print(f"OS / Python       : {hw['os_name']} {hw['os_release']} / Python {hw['python_version']}")
        print(f"GPU               : {gpu_summary}")
        print(f"RAM / Disk Free   : {hw['ram_available_gb']}/{hw['ram_total_gb']} GiB RAM | {hw['disk_free_gb']} GiB disk free")
        print(f"Est. Download     : ~{gate['estimated_download_gb']} GB (weights + wheels)")
        print(f"Fixtures OK       : {result['fixtures_ok']} ({len(result['fixture_checks'])} verified)")
        print(f"Omni Deploy Valid : {result['omni_deploy_valid']}")
        print(f"L4 Hardware Gate  : {'ELIGIBLE' if gate['eligible'] else 'BLOCKED'}")
        if gate["reasons"]:
            for reason in gate["reasons"]:
                print(f"  - {reason}")

    if not result["fixtures_ok"] or not result["omni_deploy_valid"]:
        return 2
    if not args.check_only and not result["hardware_gate"]["eligible"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
