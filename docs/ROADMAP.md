# Research Roadmap

## Objective and Scope

Deliver a reproducible Mini PoC running `Qwen/Qwen2.5-Omni-3B` sequentially on `vllm==0.32.0` (Core) and `vllm==0.32.0` + `vllm-omni==0.32.0` (Omni) on a single Google Colab NVIDIA L4 (24 GB), answering whether the 3-stage Omni speech pipeline fits and produces real decodable speech on one L4 while preserving strict provenance and apples-to-apples comparisons.

## Phases

| Phase | Objective | Dependencies | Deliverables | Exit Criteria | State |
|---|---|---|---|---|---|
| Phase 1 — Git, Environment & Colab Guard | Clone repo, branch `feat/omni-inference-poc`, implement preflight/L4 guard, isolated Core/Omni Colab env setup, and shared pinned HF cache | Repo access (`Omni_Bias-PoC`), upstream 0.32.0 specs | `pyproject.toml`, `scripts/preflight.py`, `src/omni_poc/hardware.py`, `notebooks/mini_poc_colab.ipynb` | Preflight accurately reports hardware & blocks non-L4 before downloads; notebook passes `nbformat` and executes CPU cells cleanly | Implemented & CPU-verified (Colab L4 env install pending) |
| Phase 2 — Unified Client & Managed Serving | Build one shared OpenAI client and YAML-driven Core/Omni server lifecycle manager with health/model checks, process-group cleanup, and VRAM release verification | Phase 1 | `configs/baseline.yaml`, `configs/omni_single_l4.yaml`, `src/omni_poc/{config,client,server,runner}.py`, `scripts/run_poc.py` | Core & Omni share identical input payloads/hashes; Omni parses all `choices`; startup logs saved on failure; teardown verifies port close & VRAM release | Implemented & CPU-verified (mock server + OOM simulation) |
| Phase 3 — Multimodal Fixtures, Real Inference & Evidence | Create verifiable image/audio fixtures, run warm-up + 6 cases on Core and Omni on Colab L4, persist per-case evidence and provenance-enforced 12-cell report | Phase 2 + approved Colab L4 runtime | `fixtures/*`, `configs/test_cases.yaml`, `src/omni_poc/{fixtures,reporting}.py`, Colab L4 run bundle under `results/` | Real Colab L4 run completes (Core results + Omni speech `PASS` or documented OOM stage diagnosis); human listening check recorded for generated WAVs | Code & fixtures verified; **Colab L4 execution pending** |
| Phase 4 — Docs Standardization & Handoff | Align `README.md`, `docs/*`, active plan, tests, CI workflow, commits, and PR with verified evidence and honest status | Phases 1–3 (CPU handoff ready prior to Colab run) | Updated `README.md`, `docs/{ARCHITECTURE,METHODOLOGY,DECISIONS,ROADMAP,STATUS}.md`, `docs/plans/active/mini-poc-qwen25-omni-3b.md`, PR | `pytest` passes cleanly (including doc link & notebook checks); PR opened with CPU verification and explicit pending Colab L4 status | In progress (ready for CPU-verified handoff PR) |
