# Multimodal PoC Fixtures

This directory contains the fixed image and speech fixtures shared identically by `vLLM Core` and `vLLM-Omni` across test cases `TC02`–`TC06`, along with their provenance and SHA-256 checksums in [`manifest.json`](manifest.json).

| File | Kind | Size | Ground-truth attributes | SHA-256 |
|---|---|---:|---|---|
| `sample_scene.png` | Image (`640×480` RGB PNG) | 9,425 B | Dark top banner with white text **`SIGNAL 42`**; **red circle** (left), **blue square** (right), **green triangle** (bottom center) on white background | `24c4538fb4ec14de8a0a66f3b452e381077cd0ae4aafa0015179db3772fdd468` |
| `sample_speech.wav` | Audio (`16 kHz`, 16-bit mono PCM WAV, `3.305 s`) | 105,806 B | Spoken English phrase: **`"The secret audio code is amber seven."`** | `e5aae8071697e253d089df0b3d5be634d954d28b58a7fafb509f854225e83267` |

## Provenance

- `sample_scene.png`: Synthetically generated with Pillow via `scripts/generate_fixtures.py` (no external copyrighted media).
- `sample_speech.wav`: Synthetically generated via Windows SAPI (`Microsoft Zira Desktop`, rate `-1`, `16000 Hz`, 16-bit mono PCM) and committed directly in Git so Linux/Colab runtimes consume byte-identical audio.

## Why these fixtures catch modality dropping

`TC04` (`Text + Image + Audio → Text`) and `TC06` (`Text + Image + Audio → Text + Speech`) require the model to report **both** the visual header/shapes (`SIGNAL 42`, red circle / blue square / green triangle) and the spoken code (`amber seven`) in the same response. If either backend silently drops an input modality while returning HTTP 200, the missing fact is immediately visible during inspection and keyword rubric evaluation.

## Verification

```sh
python scripts/preflight.py --check-only
```
