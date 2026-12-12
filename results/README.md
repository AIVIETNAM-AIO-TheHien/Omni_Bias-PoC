# Results & Provenance Evidence

## Current Status

- **Colab L4 experimental runs:** **None recorded yet.**
- **Local CPU validation:** Verified via `pytest` (including `nbclient` execution of CPU cells in [`notebooks/mini_poc_colab.ipynb`](../notebooks/mini_poc_colab.ipynb)).
- Per repository guardrails, **no latency, VRAM, or `PASS` rows are populated** until a real Colab L4 run completes and produces a provenance-verified `manifest.json` and `comparison_table.json`.

## Directory Convention

Raw run artifacts are written to `results/runs/<run_id>/` (ignored by Git via `.gitignore` so large logs/audio are not accidentally committed during iteration). Once a verified Colab L4 run completes, its curated `comparison_table.md`, `manifest.json`, and small evidence artifacts (or a linked release/archive) can be promoted into a tracked summary under `results/<run_id>/` and referenced from [STATUS](../docs/STATUS.md).
