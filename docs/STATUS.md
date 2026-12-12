# Project status

## Latest Colab L4 run

Run [20261212T095548Z](../results/20261212T095548Z/comparison_table.md) at `55d6b0b` reached READY on both backends. Core passed four cases and has two unsupported speech cases. Omni passed all six automatic checks. TC06 text identifies SIGNAL 42 and amber seven. The two PCM WAVs decode at 24 kHz with nonzero samples (TC05 9.12 s, TC06 11.20 s). On 2026-12-12 the user listened to both clips and confirmed that the speech was clear and the requested content was present. TC05 contained the requested welcome sentence. TC06 included the image header “Signal forty-two” and the spoken code “amber seven”.

Source ZIP SHA-256: `0fcf0d4977050af7d819c3838e6feb1f2648c4dbfaccba1a9b21e45b37036c6d`.

## Earlier Colab L4 run

Run `20261212T090737Z` used commit `e80e5ca`, the pinned Qwen2.5-Omni-3B snapshot and vLLM 0.32.0 in both backend environments. Core served the four text-output cases. All four matched the fixture ground truth. Core TC05 and TC06 are unsupported.

The Omni stage 0 worker (Thinker) loaded weights, selected FlashInfer for top-k/top-p sampling, then exited during startup. FlashInfer tried to run Ninja and Python raised `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'`. The worker traceback uses the Omni Python 3.12 environment. The Python 3.13.18 field in the table describes the notebook runner. The archive does not record the worker's effective PATH or whether the Ninja binary was installed on disk.

The server exited after 58.91 s with a sampled peak of 10,018 MiB. All six Omni cases were NOT TESTED in that run.

## Evidence

- [Original comparison table](../results/20261212T090737Z/comparison_table.md)
- Source archive `20261212T090737Z_evidence.zip`, SHA-256 `361ac131f04dc93027c3ba8a8254ab322ecdd41c710ef8745bfdd4358b923ea2`. Inspect `omni/server.log` for the stage 0 traceback and `manifest.json` for installed versions.

## Completion

All Mini PoC acceptance checks are complete. [Completed plan](plans/completed/mini-poc-qwen25-omni-3b.md)
