# Project Status

- **Last updated:** 2026-12-12
- **Branch / base revision:** `feat/omni-inference-poc` branched from `origin/main` (`eb67aa3`)

## Current Objective

Complete implementation, local CPU validation, documentation, and PR handoff for the `Qwen/Qwen2.5-Omni-3B` Mini PoC (`vllm==0.32.0` Core vs `vllm-omni==0.32.0` Omni), ready to execute on Google Colab NVIDIA L4 (24 GB).

## Verified Progress

- **Implemented & CPU-verified:**
  - Repository cloned at `feat/omni-inference-poc`; `pyproject.toml` and CI workflow updated for full package + notebook checks.
  - Baseline config (`configs/baseline.yaml`), 6-case matrix (`configs/test_cases.yaml`), and single-GPU L4 3-stage Omni deploy config (`configs/omni_single_l4.yaml`) created and validated against upstream `vllm-omni` v0.32.0 schemas.
  - Deterministic image fixture (`fixtures/sample_scene.png`) and spoken English speech fixture (`fixtures/sample_speech.wav`) generated with SHA-256 manifest (`fixtures/manifest.json`).
  - Core package (`src/omni_poc/`) implemented: config loaders, fixture/WAV validator, hardware probe & L4 guard, `VramSampler`, unified OpenAI client with multi-choice text+audio parser, process-group server lifecycle manager with OOM/stage log parser, incremental `RunStore`, and provenance-enforced 12-cell report exporter.
  - Shared CLI entry points (`scripts/preflight.py`, `scripts/run_poc.py`) and Colab notebook (`notebooks/mini_poc_colab.ipynb`) created and validated.
  - Local laptop preflight verified hardware detection (`Windows`, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, `6144 MiB`, driver `581.29`) and confirmed the L4 hardware gate stops before downloads or GPU execution.
- **Not yet completed (requires Colab L4):**
  - Installing `vllm==0.32.0` / `vllm-omni==0.32.0` wheels in isolated Python 3.12 environments on Linux + L4.
  - Downloading `Qwen/Qwen2.5-Omni-3B` @ `f75b40e3da2003cdd6e1829b1f420ca70797c34e`.
  - Running real Core and Omni servers sequentially on L4, capturing real latency/VRAM metrics, and listening to generated `TC05.wav` / `TC06.wav` outputs.

## Active Plan

- [Mini PoC: Qwen2.5-Omni-3B on vLLM Core vs vLLM-Omni](plans/active/mini-poc-qwen25-omni-3b.md)

## Blockers and Open Questions

1. **Colab L4 session pending:** Local machine is Windows with an RTX 3050 Laptop (6 GB); vLLM and vLLM-Omni require Linux and the PoC targets a single 24 GB NVIDIA L4.
2. **Primary open empirical question:** Whether `configs/omni_single_l4.yaml` (Stage 0 `0.50` + Stage 1 `0.22` + Stage 2 `0.13` = `0.85` on GPU `0`) fits inside L4 24 GB without CUDA OOM.

## Validation and Evidence

- **CPU test suite (`python -m pytest -q`):** covers doc existence/links, YAML/fixture SHA-256 integrity, 6-case payload parity, mock OpenAI Core & multi-choice Omni parsing, WAV validation, simulated Omni Stage 1 startup OOM reporting, hardware L4 gate, and `nbformat` + `nbclient` CPU execution of `notebooks/mini_poc_colab.ipynb`.
- **GPU evidence:** None yet (no fabricated latency, VRAM, or `PASS` entries).

## Next Action

Open [`notebooks/mini_poc_colab.ipynb`](../notebooks/mini_poc_colab.ipynb) on a Google Colab **L4 GPU** runtime, run Cells 1–4 to verify L4 hardware and disk space, set `APPROVE_GPU_DOWNLOAD = True`, run Cells 5–8 to collect real Core and Omni evidence, perform human listening verification on any generated `TC05.wav`/`TC06.wav`, and attach the run bundle + updated 12-cell comparison table to the PR.
