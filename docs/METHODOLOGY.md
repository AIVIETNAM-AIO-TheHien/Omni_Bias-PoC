# Research Methodology

## 1. Research Questions and Hypotheses

- **Primary empirical question:** Can the full 3-stage speech synthesis pipeline of `Qwen/Qwen2.5-Omni-3B` (`Thinker` + `Talker` + `Code2Wav`) on `vllm-omni==0.32.0` start cleanly and return valid decodable speech audio on a **single NVIDIA L4 (24 GB)** GPU?
- **Secondary question:** Under identical checkpoint revision, fixtures, input ordering, and OpenAI client payloads, how do `vllm==0.32.0` (Core) and `vllm==0.32.0` + `vllm-omni==0.32.0` (Omni) compare across the 6 multimodal input/output cases (`TC01`–`TC06`) on startup time, end-to-end HTTP latency, peak GPU VRAM, and output fidelity?

## 2. Fixtures and Ground Truth

All multimodal requests use two fixed, repository-tracked fixtures documented with SHA-256 checksums in [`fixtures/manifest.json`](../fixtures/manifest.json) and [`fixtures/README.md`](../fixtures/README.md):

| Fixture | Format | Ground truth | SHA-256 |
|---|---|---|---|
| `fixtures/sample_scene.png` | `640×480` RGB PNG | Dark top header with text `SIGNAL 42`; red circle (left), blue square (right), green triangle (bottom center) | `24c4538fb4ec14de8a0a66f3b452e381077cd0ae4aafa0015179db3772fdd468` |
| `fixtures/sample_speech.wav` | `16 kHz`, 16-bit mono PCM WAV (`3.305 s`) | Spoken phrase: `"The secret audio code is amber seven."` | `e5aae8071697e253d089df0b3d5be634d954d28b58a7fafb509f854225e83267` |

**Modality-drop safeguard:** `TC04` and `TC06` explicitly ask for facts from **both** the image (`SIGNAL 42` / colored shapes) and the audio (`amber seven`) so any silent modality drop is immediately observable in the returned output.

## 3. Experimental Protocol

1. **Pinned artifacts:**
   - Checkpoint: `Qwen/Qwen2.5-Omni-3B` pinned to commit `f75b40e3da2003cdd6e1829b1f420ca70797c34e`.
   - Core environment: isolated Python 3.12 virtualenv with `vllm==0.32.0` (no `vllm-omni` installed).
   - Omni environment: isolated Python 3.12 virtualenv with `vllm==0.32.0` and `vllm-omni==0.32.0`.
   - Shared HF cache: weights downloaded once prior to serving; download duration logged separately (`weight_download_s`).
2. **Hardware guard:** Before installing wheels or downloading weights, preflight verifies OS (`Linux`), GPU (`NVIDIA L4`, `>= 22,000 MiB`), RAM (`>= 16 GiB`), and free disk (`>= 30 GiB`). Non-L4 runtimes stop before GPU steps.
3. **Sequential isolation on one GPU:**
   - Core server starts bound to `127.0.0.1:8001`, verified via `/health` and `/v1/models`, executes 1 separate text warm-up request, then 1 measured request per supported case.
   - Core server process group is terminated; runner verifies zero surviving workers, port `8001` closed, and GPU VRAM returned within `1024 MiB` of baseline before starting Omni.
   - Omni server starts bound to `127.0.0.1:8002` with [`configs/omni_single_l4.yaml`](../configs/omni_single_l4.yaml), verified via `/health` and `/v1/models`, executes 1 text warm-up, then 1 measured request per case (`TC01`–`TC06`).
4. **Shared client contract:**
   - System prompt pinned verbatim to Qwen's required speech prompt (`configs/baseline.yaml`).
   - Fixed input part ordering: `audio_url` → `image_url` → `text`.
   - Canonical SHA-256 hashes of `messages` and full request payload saved per case (`TC01`–`TC04` share identical `messages_sha256` across Core and Omni).
   - Omni response parser iterates over **all** `choices` in `/v1/chat/completions` to capture both text (`choice.message.content`) and speech (`choice.message.audio.data`).
   - Single measured request per case is scoped strictly to this Mini PoC (not a throughput benchmark).

## 4. Test Matrix (12 Cells)

| Case | Input → Required Output | Core (`0.32.0`) | Omni (`0.32.0`) |
|---|---|---|---|
| `TC01` | Text → Text | Run | Run (`modalities=["text"]`) |
| `TC02` | Text + Image → Text | Run | Run (`modalities=["text"]`) |
| `TC03` | Text + Audio → Text | Run | Run (`modalities=["text"]`) |
| `TC04` | Text + Image + Audio → Text | Run | Run (`modalities=["text"]`) |
| `TC05` | Text → Speech | `UNSUPPORTED` (Thinker-only) | Run (`modalities=["audio"]`), save speech WAV + accompanying text if present |
| `TC06` | Text + Image + Audio → Text + Speech | `UNSUPPORTED` (Thinker-only) | Run (`modalities=["text", "audio"]`), verify both text and speech in one request |

## 5. Metrics and VRAM Sampling Protocol

- **Weight download time (`weight_download_s`):** Wall-clock seconds for `snapshot_download` into shared cache.
- **Launch-to-ready time (`launch_to_ready_s`):** Wall-clock seconds from `vllm serve` spawn until both `/health == 200` and `/v1/models` includes `Qwen/Qwen2.5-Omni-3B`.
- **Framework weight-load time (`weight_load_seconds`):** Parsed from vLLM server logs when logged separately by the framework.
- **End-to-end HTTP latency (`latency_s`):** Client wall-clock duration around `client.chat.completions.create(...)`, recorded separately for warm-up and each measured case.
- **Observed GPU VRAM (`VramSampler`):** Polls `nvidia-smi` every `0.5 s` (`vram_sample_interval_s`). Records sampling interval, baseline VRAM before launch/request, sample count, and observed peak VRAM separately for startup, warm-up, and each request.

## 6. Scoring and Failure Rules

| Status | Criterion |
|---|---|
| `PASS` | Real inference request succeeded and returned **all** required modalities: non-empty text (when text required) and decodable, non-silent PCM WAV audio (when speech required; human listening verification is also required to confirm intelligible speech). |
| `FAIL` | Inference request was sent, but raised an HTTP/SDK error or returned missing/empty/invalid/silent required output. |
| `UNSUPPORTED` | Backend cannot support the requested modality by design, backed by explicit citation for exact backend, checkpoint, and version. |
| `NOT TESTED` | No inference request was sent, always paired with an explicit reason (e.g., `hardware_gate_blocked`, `startup_oom (stage_1_talker)`, or `dry_run`). |

- **Factual correctness** against fixture ground truth (`MATCH` / `PARTIAL` / `MISMATCH` / `NEEDS_LISTENING` / `N/A`) is recorded **separately** from `PASS` / `FAIL` so modality delivery and semantic accuracy are never conflated.
- **Omni startup OOM policy:** If Omni fails to start on L4 (e.g., CUDA OOM), record `startup.status = FAIL`, capture full `server.log`, failed stage (`stage_0_thinker` / `stage_1_talker` / `stage_2_code2wav`), effective deploy YAML, and observed startup peak VRAM; mark all unsent Omni cases `NOT TESTED`; preserve completed Core results alongside Omni diagnostics. Any change to model, framework, GPU, or precision must be proposed separately before retrying.

## 7. Artifacts and Provenance

Every run persists `manifest.json`, `server.log`, `startup.json`, `warmup.json`, `teardown.json`, incremental `cases/<TCxx>.json`, raw outputs (`outputs/<TCxx>.{txt,wav}`), and `comparison_table.{md,json}`. Report generation enforces provenance validation and refuses to emit an experimental table without a valid manifest.
