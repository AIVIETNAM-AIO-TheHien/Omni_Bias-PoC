# Plan: Mini PoC — `Qwen/Qwen2.5-Omni-3B` on vLLM Core (`0.32.0`) vs vLLM-Omni (`0.32.0`)

## Objective and Scope

- **Objective:** Build, validate on CPU, and prepare for Google Colab NVIDIA L4 (24 GB) a reproducible Mini PoC comparing `Qwen/Qwen2.5-Omni-3B` (`f75b40e3da2003cdd6e1829b1f420ca70797c34e`) served sequentially on `vllm==0.32.0` (Core) and `vllm==0.32.0` + `vllm-omni==0.32.0` (Omni) across 6 multimodal cases (`TC01`–`TC06`).
- **Primary empirical question:** Does the 3-stage Omni speech generation pipeline (`Thinker` + `Talker` + `Code2Wav`) boot and generate valid, intelligible speech on a single 24 GB L4?
- **Non-goals:** Multi-request throughput benchmarking, quantization/precision tuning prior to observing baseline `bfloat16` behavior, video inputs, or multi-GPU deployments.

## Dependencies and Affected Files

- Upstream pinned baseline: `Qwen/Qwen2.5-Omni-3B` @ `f75b40e3da2003cdd6e1829b1f420ca70797c34e`, `vllm==0.32.0`, `vllm-omni==0.32.0`.
- Affected files:
  - `pyproject.toml`, `.github/workflows/checks.yml`
  - `configs/baseline.yaml`, `configs/test_cases.yaml`, `configs/omni_single_l4.yaml`
  - `fixtures/sample_scene.png`, `fixtures/sample_speech.wav`, `fixtures/manifest.json`, `fixtures/README.md`
  - `src/omni_poc/{__init__,config,fixtures,hardware,client,server,reporting,runner}.py`
  - `scripts/{preflight,run_poc,generate_fixtures}.py`
  - `notebooks/mini_poc_colab.ipynb`
  - `tests/{test_docs,test_configs_and_fixtures,test_client_and_reporting,test_server_and_hardware,test_notebook}.py`
  - `README.md`, `results/README.md`, `docs/{ARCHITECTURE,METHODOLOGY,DECISIONS,ROADMAP,STATUS}.md`

## Acceptance Criteria and Validation Commands

- **Local CPU acceptance checks:**
  - `python scripts/preflight.py --check-only` verifies configs, fixtures SHA-256, and L4 hardware gate.
  - `python -m pytest -q` passes all tests including `test_docs.py` (Markdown links) and `test_notebook.py` (`nbformat` validation + `nbclient` CPU execution from clean checkout).
  - Blocked-run and simulated-OOM reports preserve strict provenance and never fabricate `PASS`, latency, or VRAM numbers.
- **Colab L4 acceptance checks (required before moving this plan to `docs/plans/completed/`):**
  - Isolated `vllm-core` and `vllm-omni` Python 3.12 environments verify CUDA + imports on Linux L4.
  - Shared pinned HF snapshot downloads once with logged duration.
  - Sequential execution completes Core → VRAM release verification → Omni (producing either real `TC05`/`TC06` WAV files verified by human listening, or a complete startup OOM stage diagnosis with Core results preserved).
  - Curated 12-cell comparison table and run provenance linked in `docs/STATUS.md` and the PR.

## Implementation Checklist

- [x] Clone `Omni_Bias-PoC` into `omni-inference-poc` and branch `feat/omni-inference-poc` from `origin/main` (`eb67aa3`)
- [x] Pin `Qwen/Qwen2.5-Omni-3B` SHA, `vllm==0.32.0`, `vllm-omni==0.32.0`, and author single-GPU L4 deploy YAML (`configs/omni_single_l4.yaml`)
- [x] Generate deterministic image + spoken WAV fixtures with SHA-256 manifest (`fixtures/`)
- [x] Implement shared `omni_poc` client, server lifecycle, VRAM sampler, OOM diagnostics, incremental `RunStore`, and provenance-enforced reporting
- [x] Build CLI entry points (`scripts/preflight.py`, `scripts/run_poc.py`) and Colab notebook (`notebooks/mini_poc_colab.ipynb`)
- [x] Add and pass full CPU `pytest` suite (configs, fixtures, mock OpenAI multi-choice client, simulated OOM, hardware gate, `nbformat` + `nbclient`)
- [x] Update `README.md`, `results/README.md`, and owning `docs/*.md`
- [x] Run end-to-end on Google Colab NVIDIA L4 (24 GB) after download approval
- [x] Perform human listening verification on Omni `TC05.wav` / `TC06.wav` (if Omni fits on L4) or document OOM stage diagnosis
- [x] After listening review, move plan to `docs/plans/completed/`

## Progress and Evidence

- **2026-12-12 (CPU implementation & verification):** All code, configs, fixtures, notebook, tests, and documentation completed on `feat/omni-inference-poc`. Local Windows laptop (`RTX 3050 6GB`) confirmed L4 gate stops cleanly before downloads or server launch.

## Decisions and Blockers

- Recorded decisions: `ADR-001` through `ADR-004` in [`docs/DECISIONS.md`](../../DECISIONS.md).
- Colab L4 run `20261212T090737Z` reached Core inference. Omni stopped during stage 0 startup while invoking Ninja. The corrected launcher reached READY in 20261212T095548Z.

## Final Results and Remaining Limitations

- [First L4 run](../../../results/20261212T090737Z/comparison_table.md). [Successful L4 rerun](../../../results/20261212T095548Z/comparison_table.md). The user confirmed intelligibility and completeness for both WAV files.
