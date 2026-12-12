#!/usr/bin/env python3
"""CLI entry point for the Qwen2.5-Omni-3B Mini PoC runner (shared with the Colab notebook)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from omni_poc.runner import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-Omni-3B sequentially on vLLM Core 0.32.0 and vLLM-Omni 0.32.0."
    )
    parser.add_argument(
        "--backend",
        choices=("both", "core", "omni"),
        default="both",
        help="Which backend(s) to execute sequentially (default: both).",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run ID.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory to place run outputs (default: results/runs).",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional local path to the pinned Hugging Face snapshot.",
    )
    parser.add_argument(
        "--weight-download-s",
        type=float,
        default=None,
        help="Optional separately timed model snapshot download duration in seconds.",
    )
    parser.add_argument("--core-vllm-bin", default=None, help="Path to isolated vLLM Core executable.")
    parser.add_argument("--omni-vllm-bin", default=None, help="Path to isolated vLLM-Omni executable.")
    parser.add_argument("--core-python-bin", default=None, help="Path to isolated vLLM Core Python binary.")
    parser.add_argument("--omni-python-bin", default=None, help="Path to isolated vLLM-Omni Python binary.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs/fixtures and export a provenance-backed NOT TESTED report without starting servers.",
    )
    parser.add_argument(
        "--allow-non-l4",
        action="store_true",
        help="Override the L4 hardware guard (intended for explicit testing only; actual hardware is still recorded).",
    )
    args = parser.parse_args()

    backends = ("core", "omni") if args.backend == "both" else (args.backend,)
    outcome = run_experiment(
        repo_root=REPO_ROOT,
        backends=backends,
        run_id=args.run_id,
        output_root=args.output_root,
        model_path_override=args.model_path,
        weight_download_s=args.weight_download_s,
        core_vllm_bin=args.core_vllm_bin,
        omni_vllm_bin=args.omni_vllm_bin,
        core_python_bin=args.core_python_bin,
        omni_python_bin=args.omni_python_bin,
        dry_run=args.dry_run,
        allow_non_l4=args.allow_non_l4,
    )

    summary = {
        "run_dir": outcome["run_dir"],
        "comparison_json": outcome["comparison_json"],
        "comparison_md": outcome["comparison_md"],
        "executed_gpu": outcome["executed_gpu"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
