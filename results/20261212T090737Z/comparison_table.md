# Mini PoC Run Report — `20261212T090737Z`

## Provenance

- **Created (UTC):** `2026-12-12T09:07:37.321630+00:00`
- **Git SHA:** `e80e5caa74e6bbc4c91c7dd63ac7f421277daa7b`
- **Model:** `Qwen/Qwen2.5-Omni-3B` @ `f75b40e3da2003cdd6e1829b1f420ca70797c34e`
- **OS / Python:** `Linux 6.6.159+` / Python `3.13.18`
- **GPU:** `NVIDIA L4 (23034 MiB, driver 580.82.07)`
- **RAM / Free Disk:** `52.96 GiB` RAM / `215.03 GiB` free disk
- **L4 Hardware Gate:** `ELIGIBLE`
- **Weight Download Time:** `0.043 s`
- **VRAM Sampling Interval:** `0.5 s`

## Backend Startup & Teardown

| Backend | Startup Status | Launch→Ready (s) | Weight Load (s) | Baseline→Peak Startup VRAM (MiB) | OOM / Failed Stage | VRAM Released |
|---|---|---:|---:|---|---|---|
| vLLM Core | `READY` | 56.91 | 6.71 | 0 → 19216 | None | yes |
| vLLM-Omni | `FAIL` | 58.91 | 4.44 | 0 → 10018 | None | yes |

## 12-Cell Modality Comparison Matrix

| Case | Input → Required Output | vLLM Core (`0.32.0`) | vLLM-Omni (`0.32.0`) |
|---|---|---|---|
| `TC01` (Text to Text) | text → text | **PASS** · 1.40s · peak 19218 MiB · fact: MATCH | **NOT TESTED** · startup_failed: Server process exited prematurely with code 1 |
| `TC02` (Text + Image to Text) | text + image → text | **PASS** · 2.05s · peak 19272 MiB · fact: MATCH | **NOT TESTED** · startup_failed: Server process exited prematurely with code 1 |
| `TC03` (Text + Audio to Text) | text + audio → text | **PASS** · 1.56s · peak 19278 MiB · fact: MATCH | **NOT TESTED** · startup_failed: Server process exited prematurely with code 1 |
| `TC04` (Text + Image + Audio to Text) | text + image + audio → text | **PASS** · 2.14s · peak 19278 MiB · fact: MATCH | **NOT TESTED** · startup_failed: Server process exited prematurely with code 1 |
| `TC05` (Text to Speech) | text → audio | **UNSUPPORTED** · vLLM Core 0.32.0 serves Qwen/Qwen2.5-Omni-3B via Qwen2_5OmniThinkerForConditionalGenera... | **NOT TESTED** · startup_failed: Server process exited prematurely with code 1 |
| `TC06` (Text + Image + Audio to Text + Speech) | text + image + audio → text + audio | **UNSUPPORTED** · vLLM Core 0.32.0 serves Qwen/Qwen2.5-Omni-3B via Qwen2_5OmniThinkerForConditionalGenera... | **NOT TESTED** · startup_failed: Server process exited prematurely with code 1 |

## Scoring Notes

- `PASS` means real inference returned every required modality (non-empty text; decodable non-silent WAV for speech, pending human listening verification).
- Factual accuracy against fixture ground truth (`fact: MATCH / PARTIAL / MISMATCH / NEEDS_LISTENING`) is tracked separately from `PASS`/`FAIL`.
- `UNSUPPORTED` cites the exact backend, checkpoint, and version scope.
- `NOT TESTED` indicates no inference request was sent, together with the explicit reason.
