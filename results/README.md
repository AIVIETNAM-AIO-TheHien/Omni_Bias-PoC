# Results & Provenance Evidence

## Latest run

[Comparison table](20261212T095548Z/comparison_table.md) · [TC05 speech](20261212T095548Z/omni/outputs/TC05.wav) · [TC06 speech](20261212T095548Z/omni/outputs/TC06.wav). Both servers reached READY.

## Earlier Colab L4 run

[Original comparison table](20261212T090737Z/comparison_table.md) from commit `e80e5ca`. The table preserves the original parser output. Inspection of `omni/server.log` subsequently identified the missing executable and failing stage. See [project status](../docs/STATUS.md).

## Directory Convention

Raw run artifacts are written to `results/runs/<run_id>/` (ignored by Git via `.gitignore` so large logs/audio are not accidentally committed during iteration). Once a verified Colab L4 run completes, its curated `comparison_table.md`, `manifest.json`, and small evidence artifacts (or a linked release/archive) can be promoted into a tracked summary under `results/<run_id>/` and referenced from [STATUS](../docs/STATUS.md).
