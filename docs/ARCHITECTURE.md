# Architecture

This document describes the **implemented** modules, entry points, data flow, and extension boundaries of the `Qwen2.5-Omni-3B` Mini PoC.

## Module Map

| Area | Entry point or path | Responsibility | Relevant checks |
|---|---|---|---|
| Configs | [`configs/baseline.yaml`](../configs/baseline.yaml), [`configs/test_cases.yaml`](../configs/test_cases.yaml), [`configs/omni_single_l4.yaml`](../configs/omni_single_l4.yaml) | Model profile, pinned HF SHA, vLLM/Omni 0.32.0 settings, 6-case matrix, single-GPU L4 3-stage deploy YAML | `tests/test_configs_and_fixtures.py` |
| Fixtures | [`fixtures/sample_scene.png`](../fixtures/sample_scene.png), [`fixtures/sample_speech.wav`](../fixtures/sample_speech.wav), [`fixtures/manifest.json`](../fixtures/manifest.json) | Fixed multimodal inputs with ground-truth attributes and SHA-256 digests | `tests/test_configs_and_fixtures.py` |
| Config loader | [`src/omni_poc/config.py`](../src/omni_poc/config.py) | Typed YAML loaders and validators (loopback binding, 3-stage single-GPU invariants, unsupported citations) | `tests/test_configs_and_fixtures.py` |
| Fixture utils | [`src/omni_poc/fixtures.py`](../src/omni_poc/fixtures.py) | SHA-256 verification, base64 data URL encoding, canonical payload hashing, stdlib WAV PCM validation | `tests/test_configs_and_fixtures.py` |
| Hardware & VRAM | [`src/omni_poc/hardware.py`](../src/omni_poc/hardware.py) | OS/GPU/RAM/disk preflight, L4 hardware gate, background `nvidia-smi` VRAM sampler, post-teardown VRAM release wait | `tests/test_server_and_hardware.py` |
| Unified client | [`src/omni_poc/client.py`](../src/omni_poc/client.py) | OpenAI SDK client (`/v1/chat/completions`), fixed input ordering, Omni multi-choice text+audio parser, separate factual correctness evaluator | `tests/test_client_and_reporting.py` |
| Server lifecycle | [`src/omni_poc/server.py`](../src/omni_poc/server.py) | `vllm serve` CLI construction, process-group isolation & cleanup, `/health` + `/v1/models` readiness, OOM/stage log diagnostics | `tests/test_server_and_hardware.py` |
| Reporting | [`src/omni_poc/reporting.py`](../src/omni_poc/reporting.py) | Incremental per-case persistence (`RunStore`) and provenance-enforced 12-cell comparison table generation | `tests/test_client_and_reporting.py` |
| Shared runner | [`src/omni_poc/runner.py`](../src/omni_poc/runner.py) | Orchestrator shared by CLI and Colab notebook: preflight → Core → teardown/VRAM check → Omni → teardown → report | `tests/test_client_and_reporting.py`, `tests/test_server_and_hardware.py` |
| CLI scripts | [`scripts/preflight.py`](../scripts/preflight.py), [`scripts/run_poc.py`](../scripts/run_poc.py), [`scripts/generate_fixtures.py`](../scripts/generate_fixtures.py) | Local/Colab CLI entry points and deterministic fixture builder | `python scripts/preflight.py --check-only` |
| Notebook | [`notebooks/mini_poc_colab.ipynb`](../notebooks/mini_poc_colab.ipynb) | Clean Colab L4 workflow (CPU-safe preflight/guard cells + isolated `uv` envs + shared HF cache + shared runner) | `tests/test_notebook.py` |
| Tests | [`tests/`](../tests/) | Markdown doc checks, config/fixture checks, mock OpenAI & OOM tests, `nbformat`/`nbclient` notebook checks | `python -m pytest -q` |

## Shared Execution Flow

Both `scripts/run_poc.py` and `notebooks/mini_poc_colab.ipynb` invoke `omni_poc.runner.run_experiment(...)`. No serving logic or request-building logic is duplicated in the notebook:

1. **Preflight & Gate:** Loads YAMLs, validates single-GPU Omni deploy config, verifies fixture SHA-256 digests, probes hardware (`nvidia-smi`, RAM, disk, OS), and evaluates the L4 hardware gate. If blocked or `--dry-run`, persists `manifest.json` and exports a provenance-backed `NOT TESTED` / `UNSUPPORTED` 12-cell report without launching any server.
2. **Backend Run (Core, then Omni):**
   - Captures baseline GPU VRAM and starts a background `VramSampler` thread.
   - Launches `vllm serve` (using the backend's isolated Python environment binary) bound to `127.0.0.1` in its own process group, streaming all stdout/stderr to `<backend>/server.log`.
   - Polls `/health` and verifies `served_model_name` in `/v1/models`.
   - If startup fails (e.g., CUDA OOM on Omni Stage 1/2), saves `startup.json` with parsed OOM/stage diagnostics and startup peak VRAM, marks unsent executable cases `NOT TESTED`, and continues cleanup cleanly.
   - If ready, runs one separate text warm-up request (`warmup.json`), then runs `TC01`–`TC06` sequentially with per-request VRAM sampling and immediate per-case disk persistence (`cases/<TCxx>.json` and `outputs/<TCxx>.{txt,wav}`).
3. **Teardown & Isolation Check:** Terminates the entire spawned process group (SIGTERM → SIGKILL fallback), confirms worker PIDs exited, confirms `127.0.0.1:<port>` closed, and waits for GPU VRAM to return within tolerance of baseline before starting the next backend.
4. **Report Export:** `export_comparison_artifacts` validates mandatory provenance fields in `manifest.json` and renders `comparison_table.json` and `comparison_table.md`.

## Extending to Future Models (Profile-First vs Adapter Boundary)

This codebase is structured so adding a new multimodal/omni model starts with **configuration, not custom glue code**:

1. **Add a model profile:** Copy `configs/baseline.yaml` (updating `model.profile`, `repo_id`, pinned `revision`, `served_model_name`, `system_prompt`, and backend `architecture`/`deploy_config`).
2. **Reuse the same 6 test cases (`TC01`–`TC06`) and fixtures:** Run `scripts/preflight.py` and `scripts/run_poc.py` unchanged to test whether the new model already conforms to OpenAI `/v1/chat/completions` (`audio_url` / `image_url`, `modalities`, and `choices[*].message.{content,audio}`).
3. **When an adapter is genuinely required:** Introduce a backend/model adapter module under `src/omni_poc/` **only** when running the standard 6 cases exposes a concrete protocol incompatibility that configuration alone cannot express—for example:
   - different multimodal input schema (e.g., `input_audio` instead of `audio_url`),
   - non-standard speech output transport (e.g., separate `/v1/audio/speech` endpoint or raw PCM stream without WAV container),
   - custom request-level `extra_body` / `sampling_params_list` required per model family.

This keeps the shared OpenAI client minimal while using the 6-case suite as an objective probe for where adapters are actually needed.
