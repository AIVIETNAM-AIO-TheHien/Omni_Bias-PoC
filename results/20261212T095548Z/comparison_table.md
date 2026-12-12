# Mini PoC Run Report — `20261212T095548Z`

## Provenance

- **Created (UTC):** `2026-12-12T09:55:49.028892+00:00`
- **Git SHA:** `55d6b0b186b3c21d07e5afeaa49e515d1b2fabbe`
- **Model:** `Qwen/Qwen2.5-Omni-3B` @ `f75b40e3da2003cdd6e1829b1f420ca70797c34e`
- **OS / Python:** `Linux 6.6.159+` / Python `3.13.18`
- **GPU:** `NVIDIA L4 (23034 MiB, driver 580.82.07)`
- **RAM / Free Disk:** `52.96 GiB` RAM / `215.18 GiB` free disk
- **L4 Hardware Gate:** `ELIGIBLE`
- **Weight Download Time:** `36.504 s`
- **VRAM Sampling Interval:** `0.5 s`

## Backend Startup & Teardown

| Backend | Startup Status | Launch→Ready (s) | Weight Load (s) | Baseline→Peak Startup VRAM (MiB) | OOM / Failed Stage | VRAM Released |
|---|---|---:|---:|---|---|---|
| vLLM Core | `READY` | 81.28 | 10.71 | 0 → 19216 | None | yes |
| vLLM-Omni | `READY` | 176.78 | 17.85 | 0 → 18387 | None | yes |

## 12-Cell Modality Comparison Matrix

| Case | Input → Required Output | vLLM Core (`0.32.0`) | vLLM-Omni (`0.32.0`) |
|---|---|---|---|
| `TC01` (Text to Text) | text → text | **PASS** · 1.40s · peak 19218 MiB · fact: MATCH | **PASS** · 1.62s · peak 18387 MiB · fact: MATCH |
| `TC02` (Text + Image to Text) | text + image → text | **PASS** · 2.18s · peak 19272 MiB · fact: MATCH | **PASS** · 2.78s · peak 18443 MiB · fact: MATCH |
| `TC03` (Text + Audio to Text) | text + audio → text | **PASS** · 1.63s · peak 19278 MiB · fact: MATCH | **PASS** · 1.69s · peak 18447 MiB · fact: MATCH |
| `TC04` (Text + Image + Audio to Text) | text + image + audio → text | **PASS** · 2.10s · peak 19278 MiB · fact: MATCH | **PASS** · 2.94s · peak 18471 MiB · fact: MATCH |
| `TC05` (Text to Speech) | text → audio | **UNSUPPORTED** · vLLM Core 0.32.0 serves Qwen/Qwen2.5-Omni-3B via Qwen2_5OmniThinkerForConditionalGenera... | **PASS** · 18.66s · peak 18689 MiB · fact: NEEDS_LISTENING |
| `TC06` (Text + Image + Audio to Text + Speech) | text + image + audio → text + audio | **UNSUPPORTED** · vLLM Core 0.32.0 serves Qwen/Qwen2.5-Omni-3B via Qwen2_5OmniThinkerForConditionalGenera... | **PASS** · 22.62s · peak 18767 MiB · fact: MATCH |

## Scoring Notes

- `PASS` means real inference returned every required modality (non-empty text; decodable non-silent WAV for speech, pending human listening verification).
- Factual accuracy against fixture ground truth (`fact: MATCH / PARTIAL / MISMATCH / NEEDS_LISTENING`) is tracked separately from `PASS`/`FAIL`.
- `UNSUPPORTED` cites the exact backend, checkpoint, and version scope.
- `NOT TESTED` indicates no inference request was sent, together with the explicit reason.
