# Decision Log

## ADR-001: Pin `Qwen/Qwen2.5-Omni-3B` with `vllm==0.32.0` and `vllm-omni==0.32.0`

- **Date:** 2026-12-12
- **Status:** Accepted
- **Context:** vLLM-Omni requires a matching minor version of vLLM Core and both projects evolve rapidly. Comparing Core and Omni across different vLLM versions would confound engine differences with Omni stage overhead.
- **Options considered:**
  1. Pin `vllm==0.32.0` for Core and `vllm==0.32.0` + `vllm-omni==0.32.0` for Omni (matching PyPI wheels).
  2. Install floating latest releases or source builds from `main`.
- **Decision:** Pin `vllm==0.32.0` for both modes, add `vllm-omni==0.32.0` for Omni, and pin `Qwen/Qwen2.5-Omni-3B` to Hugging Face commit `f75b40e3da2003cdd6e1829b1f420ca70797c34e`.
- **Rationale:** Both `vllm==0.32.0` and `vllm-omni==0.32.0` are published on PyPI (`requires_python >=3.11,<3.14`), and official 0.32.0 registries list `Qwen2_5OmniThinkerForConditionalGeneration` (Core) and `Qwen2_5OmniForConditionalGeneration` (Omni).
- **Evidence:** Verified against Core/Omni 0.32.0 model registries, PyPI metadata, and Hugging Face model API. Actual CUDA/driver compatibility on Colab L4 remains to be verified at runtime.
- **Consequences:** Reproducible wheels and clear version provenance; if Colab's driver disagrees with `cu130`, the mismatch will be surfaced cleanly in Cell 5 before weight download.

## ADR-002: Custom Single-GPU L4 Deploy YAML Partitioning All 3 Omni Stages on GPU `0`

- **Date:** 2026-12-12
- **Status:** Proposed (pending Colab L4 empirical validation)
- **Context:** The official `vllm-omni` v0.32.0 deploy config (`vllm_omni/deploy/qwen2_5_omni.yaml`) pins Stage 1 (`talker`) to `devices: "1"` and was verified on `2× H100`. Our target runtime is a single Colab NVIDIA L4 (24 GB).
- **Options considered:**
  1. Create a single-GPU deploy YAML (`configs/omni_single_l4.yaml`) pinning stages `0`, `1`, and `2` to `devices: "0"` with partitioned `gpu_memory_utilization` (`0.50 + 0.22 + 0.13 = 0.85`), `max_model_len: 4096`, `max_num_seqs: 1`, and `enable_flashinfer_autotune: false` on Stage 2.
  2. Immediately switch to quantized weights or a multi-GPU cloud VM.
- **Decision:** Implement option 1 first to directly test the PoC's primary empirical question without silently altering precision or hardware.
- **Rationale:** Preserves apples-to-apples `bfloat16` comparison against Core on a single L4 while keeping per-stage memory reservations below `1.0` and following upstream Stage 2 flashinfer/eager constraints.
- **Evidence:** Validated against `vllm_omni/config/stage_config.py` (`StageDeployConfig`) from tag `v0.32.0` and unit-tested in `tests/test_configs_and_fixtures.py`. Fit on physical L4 24 GB is unverified until Colab execution.
- **Consequences:** If Omni OOMs during startup on L4, the runner records the exact failing stage and peak VRAM, marks unsent Omni cases `NOT TESTED`, preserves Core results, and surfaces data to propose precision/hardware changes separately.

## ADR-003: Isolated Core and Omni Python 3.12 Environments with Shared Pinned HF Cache

- **Date:** 2026-12-12
- **Status:** Accepted
- **Context:** Installing `vllm-omni` into the same Python environment as `vllm` introduces extra plugins, entry points, and audio decoder defaults that could alter Core baseline behavior.
- **Options considered:**
  1. One shared Colab environment for both backends.
  2. Two isolated `uv` Python 3.12 environments (`/content/envs/vllm-core` and `/content/envs/vllm-omni`) sharing one HF snapshot cache (`/content/hf_cache`).
- **Decision:** Use option 2.
- **Rationale:** Guarantees zero dependency or plugin bleed into the Core baseline while avoiding redundant ~11.5 GB model downloads.
- **Evidence:** Supported cleanly by `run_experiment(..., core_vllm_bin=..., omni_vllm_bin=..., core_python_bin=..., omni_python_bin=...)` which also records actual installed versions per environment.
- **Consequences:** Slightly longer one-time wheel install in Colab (~2 environments), offset by shared `uv` package cache and strict experimental isolation.

## ADR-004: Synthetic Deterministic Fixtures with Cross-Modal Verification Prompts

- **Date:** 2026-12-12
- **Status:** Accepted
- **Context:** Relying on remote third-party media URLs introduces network flakiness, hash drift, and license ambiguity, while generic prompts ("describe this") make silent modality dropping hard to detect.
- **Options considered:**
  1. Fetch upstream S3/HF demo media URLs at runtime.
  2. Commit small, original, SHA-256-verified fixtures (`fixtures/sample_scene.png`, `fixtures/sample_speech.wav`) with unmistakable visual (`SIGNAL 42` + colored shapes) and spoken (`amber seven`) tokens required jointly in `TC04` and `TC06`.
- **Decision:** Use option 2.
- **Rationale:** Byte-identical inputs across Windows CPU checks and Colab L4 runs, zero external media dependencies, and immediate visibility if either backend drops image or audio inputs.
- **Evidence:** Both fixtures verified via `verify_fixtures()` and `inspect_wav_bytes()` in `tests/test_configs_and_fixtures.py`.
- **Consequences:** Small repository footprint (~115 KB total); human listening check is still required for generated speech outputs (`TC05`, `TC06`).
