# Omni Inference Mini PoC — `Qwen2.5-Omni-3B` on vLLM Core vs vLLM-Omni

Minimal, reproducible proof of concept comparing **`Qwen/Qwen2.5-Omni-3B`** served sequentially on **`vllm==0.32.0` (Core)** and **`vllm==0.32.0` + `vllm-omni==0.32.0` (Omni)** using one shared OpenAI-compatible client, one pinned Hugging Face checkpoint, one fixed set of multimodal fixtures, and a 6-case × 2-backend (12-cell) evaluation matrix.

> [!IMPORTANT]
> **Current experimental status:** All repository code, single-GPU L4 deploy YAML, fixtures, Colab notebook, and CPU tests have been implemented and verified locally. **Real GPU execution on Google Colab L4 (24 GB) has not yet been run.** No latency, VRAM, or `PASS` claims are recorded until a real Colab L4 run completes with provenance. See [STATUS](docs/STATUS.md) and [results/README.md](results/README.md).

## Pinned Baseline

| Component | Baseline value |
|---|---|
| Checkpoint | `Qwen/Qwen2.5-Omni-3B` @ [`f75b40e3da2003cdd6e1829b1f420ca70797c34e`](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/commit/f75b40e3da2003cdd6e1829b1f420ca70797c34e) |
| Core backend | `vllm==0.32.0` (`Qwen2_5OmniThinkerForConditionalGeneration`, text output only) |
| Omni backend | `vllm==0.32.0` + `vllm-omni==0.32.0` (`Qwen2_5OmniForConditionalGeneration`, Thinker + Talker + Code2Wav) |
| Single-GPU deploy YAML | [`configs/omni_single_l4.yaml`](configs/omni_single_l4.yaml) (all 3 stages pinned to GPU `0`) |
| Target GPU runtime | Google Colab Linux + NVIDIA L4 (24 GB), Python 3.12, isolated `uv` environments |
| Key empirical question | Does the 3-stage Omni speech pipeline boot and return decodable speech on **one L4 24 GB**? |

## Quickstart (Local CPU Validation)

With Python 3.11+ installed:

```sh
python -m pip install -e ".[dev]"
python scripts/preflight.py --check-only
python -m pytest -q
```

- `scripts/preflight.py --check-only` verifies hardware, disk, RAM, fixture SHA-256 digests, single-GPU Omni YAML, and OpenAI payload hashes across all 6 test cases.
- `python -m pytest -q` runs starter doc-link checks, config/fixture integrity tests, mock OpenAI client & multi-choice text+audio parsing tests, OOM/stage log diagnostic tests, hardware-gate tests, and `nbformat` + `nbclient` CPU execution of [`notebooks/mini_poc_colab.ipynb`](notebooks/mini_poc_colab.ipynb).

To test a full dry-run report export locally (writes `NOT TESTED` / `UNSUPPORTED` with full provenance and zero GPU usage):

```sh
python scripts/run_poc.py --dry-run --run-id local-dry-run
```

## Running on Google Colab L4

1. Open [`notebooks/mini_poc_colab.ipynb`](notebooks/mini_poc_colab.ipynb) in Google Colab and select **Runtime → Change runtime type → L4 GPU**.
2. Run Cells 1–4 first to inspect the assigned GPU, free VRAM, driver, RAM, free disk, estimated download (~18 GB total for weights + wheels), fixture checksums, and OpenAI payloads.
   - If Colab assigns a non-L4 GPU (e.g., T4 or CPU), Cell 4 stops cleanly **before** installing wheels or downloading weights.
3. Once an L4 is confirmed and you approve the download, set `APPROVE_GPU_DOWNLOAD = True` in Cell 1 (or `OMNI_POC_APPROVE_GPU=true`) and run Cells 5–8:
   - **Cell 5:** Creates two isolated Python 3.12 environments (`/content/envs/vllm-core` and `/content/envs/vllm-omni`) via `uv` (`--torch-backend=cu130`) and verifies CUDA/imports in both.
   - **Cell 6:** Downloads `Qwen/Qwen2.5-Omni-3B` pinned to `f75b40e3da2003cdd6e1829b1f420ca70797c34e` once into `/content/hf_cache` and records download duration separately.
   - **Cell 7:** Invokes the same `omni_poc.runner.run_experiment` orchestrator used by `scripts/run_poc.py` (Core → teardown & VRAM release check → Omni → teardown).
   - **Cell 8:** Renders `comparison_table.md`, provides inline audio players for `TC05.wav` / `TC06.wav` human listening verification, and archives the run folder into a downloadable `.zip`.

## How to Read Results and Locate Outputs

Every execution writes an isolated run directory under `results/runs/<run_id>/` (persisted incrementally after each test case so results survive Colab interruptions):

```text
results/runs/<run_id>/
├── manifest.json              # Git SHA, model SHA, hardware, installed versions, effective configs, fixture hashes
├── comparison_table.md        # Human-readable 12-cell matrix + startup/teardown table
├── comparison_table.json      # Machine-readable provenance-backed report
├── core/
│   ├── server.log             # Full stdout/stderr (saved even if startup fails)
│   ├── startup.json           # Launch→ready time, weight-load time, startup peak VRAM, OOM/stage diagnostics
│   ├── warmup.json            # Separate warm-up request latency and VRAM
│   ├── teardown.json          # Worker exit, port close, and VRAM release verification
│   ├── cases/TC01.json ...    # Per-case status, latency, peak VRAM, payload SHA-256, correctness
│   └── outputs/TC01.txt ...   # Raw model text outputs
└── omni/
    ├── server.log
    ├── startup.json           # Includes OOM stage diagnosis if 3-stage pipeline exceeds L4 24 GB
    ├── warmup.json
    ├── teardown.json
    ├── cases/TC01.json ... TC06.json
    └── outputs/TC01.txt ... TC05.wav, TC06.txt, TC06.wav
```

To inspect a specific test case (for example, Omni `TC06`):
- Open `results/runs/<run_id>/omni/cases/TC06.json` for status, latency, VRAM peak, payload hash, WAV inspection metadata, and factual correctness.
- Read `results/runs/<run_id>/omni/outputs/TC06.txt` for the returned text and listen to `results/runs/<run_id>/omni/outputs/TC06.wav` to verify spoken intelligibility.

## Documentation Map

- [AGENTS.md](AGENTS.md) — repository workflow and document ownership
- [STATUS](docs/STATUS.md) — current revision, verified checks, pending Colab run, blockers
- [ARCHITECTURE](docs/ARCHITECTURE.md) — implemented modules, shared entry points, and model profile extensibility
- [METHODOLOGY](docs/METHODOLOGY.md) — 12-cell protocol, metrics, VRAM sampling, and scoring rules
- [DECISIONS](docs/DECISIONS.md) — recorded architectural and dependency decisions
- [ROADMAP](docs/ROADMAP.md) — phase goals and exit criteria
- [Active Plan](docs/plans/active/mini-poc-qwen25-omni-3b.md) — execution checklist and acceptance criteria
