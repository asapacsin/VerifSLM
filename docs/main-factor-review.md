# Main factor review

Recorded UTC date: `2026-12-26`.  
Summary of the four core technical factors for Candidate #1 (**Compact 4-Field Structured Extraction**, `Qwen/Qwen3-0.6B` 4-bit on WebLLM `0.2.89`), keeping **measured results**, **published precedent**, and **spec targets** strictly separate.

[Technical specification](specs/distilled-local-specialist.md) · [Checklist](mvp-checklist.md) · [Full direction check](direction-check.md) · [Raw E0 evidence](e0-direction-check.json)

| Main factor | Measured so far (our repo) | Published precedent (others' results) | Our target |
| --- | --- | --- | --- |
| **1. Accuracy improvement (SFT)** | Untrained `Qwen3-0.6B` 4-bit ONNX (`n=50` dev cases): **`2.0%`** (`1/50`) strict clean JSON exact match, **`22.0%`** (`55/250`) field accuracy. **Our SFT = not run yet.** | `LiquidAI` cookbook (1.7B LoRA SFT, same `LiquidAI/structured-extraction` dataset, 10 fields): exact match **`1.0% → 81.0%`** (seen), **`0.5% → 74.0%`** (unseen); field accuracy **`29.3% → 97.7%`** (seen) / **`96.6%`** (unseen). | **`2% → ≥ 90%`** exact match on 4-field minified JSON (`≤ 3 pp` behind teacher) |
| **2. RL / GRPO lift** | **Not run yet.** | • `laminar-lm` (458M, SFT+DAPO-GRPO): **`97.0%`** valid tool JSON<br>• `Extract-0` (7B, SFT+GRPO): JSON validity **`42.7% → 89.0%`**<br>• `Pathion` (0.8B, SFT+GRPO): verified fixes **`62% → 83%`** (`pass@8`)<br>• *Counterevidence:* Dialpad found LoRA SFT beat SFT+GRPO in 15/18 settings — retain GRPO only if it beats SFT on validation. | Keep GRPO only if it improves validation accuracy over strongest SFT |
| **3. Final accuracy (after 4-bit export)** | **Not run yet.** | `Pathion` (0.8B ONNX 4-bit) and `laminar-lm` (458M Q4_0): **no significant quality drop** after 4-bit export. | **`≥ 90%`** primary (`≥ 126/140`) and **`≥ 90%`** unseen challenge (`≥ 36/40`) on the shipped 4-bit browser build |
| **4. Latency change** | **Not measured on Apple M2 yet** (Linux VM has no GPU; Chrome `158` reports `navigator.gpu = False`). Gold 4-field minified output measured at **median `44` / p95 `62` tokens** (`96% ≤ 64`). | • `Pathion` (0.8B ONNX WebGPU): cloud **`17.8 s` → browser `2–3 s`** (`2.45 s` median on ORT-WebGPU)<br>• `WebLLM 0.2.89` (`Qwen3-0.6B` 4-bit): **`~52.8 tok/s`** → `44–62` tokens ≈ **`~0.8–1.2 s` decode + prefill**. | Warm complete-response median **`≤ 2.0 s`**, p95 **`≤ 3.0 s`** on Apple M2 (Chrome & Safari); cold load **`≤ 90 s`** (`351.5 MB` MLC shards) |

## Next gates before training

1. Run independent teacher `E0` baseline (`scripts/run_e0_teacher.py` on `docs/e0-pilot-manifest.json`).
2. Run actual WebGPU base-model completion on Apple M2 Chrome & Safari (`docs/webgpu-smoke.html`).
