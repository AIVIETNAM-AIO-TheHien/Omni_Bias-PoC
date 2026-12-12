# Project status

## Colab L4 run

Run `20261212T090737Z` used commit `e80e5ca`, the pinned Qwen2.5-Omni-3B snapshot and vLLM 0.32.0 in both backend environments. Core served the four text-output cases. All four matched the fixture ground truth. Core TC05 and TC06 are unsupported.

The Omni stage 0 worker (Thinker) loaded weights, selected FlashInfer for top-k/top-p sampling, then exited during startup. FlashInfer tried to run Ninja and Python raised `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'`. The worker traceback uses the Omni Python 3.12 environment. The Python 3.13.18 field in the table describes the notebook runner. The archive does not record the worker's effective PATH or whether the Ninja binary was installed on disk.

The server exited after 58.91 s with a sampled peak of 10,018 MiB. All six Omni cases remain NOT TESTED. Whether the full three-stage pipeline fits on one L4 remains open.

## Evidence

- [Original comparison table](../results/20261212T090737Z/comparison_table.md)
- Source archive `20261212T090737Z_evidence.zip`, SHA-256 `361ac131f04dc93027c3ba8a8254ab322ecdd41c710ef8745bfdd4358b923ea2`. Inspect `omni/server.log` for the stage 0 traceback and `manifest.json` for installed versions.

## Next action

Open the updated branch notebook on Colab. A saved Drive copy can contain older cells even after the repo checkout advances. Check Ninja resolution in the Omni environment before relaunching. Preserve the original run and compare the new run ID, startup log, model outputs and any TC05/TC06 WAV files.

[Active research plan](plans/active/mini-poc-qwen25-omni-3b.md)
