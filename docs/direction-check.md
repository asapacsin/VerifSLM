# Direction check (Spec & Checklist §1 / E0)

Recorded UTC date: `2026-12-26`.  
Audits [distilled-local-specialist.md](specs/distilled-local-specialist.md), [mvp-checklist.md](mvp-checklist.md), [mvp-resources.md](mvp-resources.md), [local-specialist-reference.md](local-specialist-reference.md), and [EXPERIMENTS.md](../EXPERIMENTS.md).  
Machine-readable artifacts: [e0-direction-check.json](e0-direction-check.json) · [e0-pilot-manifest.json](e0-pilot-manifest.json) · [webgpu-smoke.html](webgpu-smoke.html) · [run_e0_teacher.py](../scripts/run_e0_teacher.py)

## 1. Executive verdict

- **Direction status:** **Conditional Go — do not start training yet.**
- **Feasibility verdict:** The fixed joint objective (`≥90%` primary & challenge success, `≤3 pp` behind teacher, warm median `≤2 s` and p95 `≤3 s` on Apple M2, cold load `≤90 s` at 100 Mbps, `<US$20` GPU) is **technically achievable on a 0.5B–0.6B student only under a tightly bounded, deterministically verifiable task whose minified output fits ≤64 tokens.**
- **Provisional Rank 1 candidate:** **Compact Structured Extraction (4–5 fields, raw minified JSON)** backed by `LiquidAI/structured-extraction` (Apache 2.0, synthetic, PII-free, built-in unseen-schema challenge split `test_unseen`).
- **Provisional Rank 2 candidate:** **Bounded Single-Schema Text-to-SQL** over the existing 8-table shop fixture (`scripts/check_sql_mvp.py`), suitable as the required second-task pipeline smoke test or fallback if structured extraction fails teacher/WebGPU checks — **with two explicit caveats**: open/cross-schema and cryptic legacy-name SQL fail at 0.5B–0.6B, and SQL GRPO hits Docker nested-Bubblewrap denial on cheap container GPU pods.
- **Two external hard gates still block closing Checklist §1:**
  1. **Independent teacher pilot (`E0`):** No teacher API key is configured in this VM; teacher accuracy across the 50-case pilots is **unmeasured** (never forecasted).
  2. **Actual WebGPU base completion on Apple M2 (Chrome + Safari):** This headless Linux x86_64 VM has no GPU (`navigator.gpu` absent in Chrome `158.0.8127.36`).

---

## 2. Audit of the Pathion reference against its primary source

[local-specialist-reference.md](local-specialist-reference.md) listed Pathion claims without a source URL. We located and verified the primary portfolio case study (`https://www.davidamosledbetter.com/portfolio/pathion`, David Ledbetter, Nov 2026). Several verified details directly constrain our MVP direction:

| Reference claim | Verified primary detail | Implication for our MVP |
| --- | --- | --- |
| `17.8 s → 2–3 s` hint latency | Distilled **5,194** GPT-5-mini hints into `Qwen3.5-0.8B` (plus 44,004 planted-bug programs, 15,806 generated cases, **46 iterations** across RTX 4090 / A100 / A40 / RTX PRO 6000) | Far beyond a 2-week / `<US$20` GPU sprint if applied to open prose hints |
| `2–3 s` browser latency | Across 40 production prompts: Native M1 GPU median `949 ms`, **ORT-WebGPU median `2,453 ms`** (`>2.0 s`!), wllama `5,775 ms`; only short opening hints hit `1.0 s` p50 | Warm median `≤2.0 s` requires **shorter outputs (`≤64` tokens)** than multi-sentence prose hints |
| `0.62 → 0.83` after GRPO | Measured as **verified code fixes at `pass@8`** (not `≥90%` single-answer `pass@1`); matching teacher reader lift required scaling to `Qwen3.5-4B` on an A100 | Prose tutoring hints on a 0.8B model did not demonstrate `≥90%` single-shot pass@1 |
| Rubric / reward check | **Placebo control:** a content-free hint scored **`0.89`** vs a real hint's **`0.74`**, forcing a two-head executable-fix verifier | Confirms prose hint rubrics are severely gameable without executable verification |
| WebGPU 2 GiB buffer ceiling at ~2.1K tokens | Verified mathematically from HF `Qwen/Qwen3.5-0.8B/config.json`: `vocab_size = 248,320` (`~1 MB`/prompt token in FP32 logits) | Standard `151,936`-vocab dense models (`Qwen3-0.6B`, `Qwen2.5-0.5B`) reduce logit/embedding footprint by ~39% |
| `619 MB` download in `75 s` | Required custom progressive chunked install (~8× single stream) | MLC `q4f16_1` sharded builds (`290–352 MB`) leave ~50 s headroom inside the `≤90 s` cold-load gate |

---

## 3. Pinned student models, export sizes, and runtime check

Verified directly against HuggingFace Hub and npm (`@mlc-ai/web-llm@0.2.89`, `@huggingface/transformers@4.3.2`, `onnxruntime-web@1.31.1`) on `2026-12-26`:

| Student model | HF commit SHA | License | Architecture & vocab | Default thinking | WebLLM `0.2.89` `q4f16_1` size / VRAM | ONNX `q4f16` size | 100 Mbps transfer (ideal / 75% eff.) | Assessment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3-0.6B` | `c1899de289a0` | Apache 2.0 | Dense `Qwen3ForCausalLM`, 28L, `151,936` | **ON** (must pass `enable_thinking=False`) | **351.5 MB** (9 shards) / `1,403 MB` | `569.8 MB` (`q4` is `919.1 MB` — fails 90 s gate!) | MLC: `28.1 s` / `37.5 s` | **Primary student candidate.** Prebuilt `Qwen3-0.6B-q4f16_1_cs1k-webgpu.wasm` reusable after LoRA merge; third-party WebGPU ref ~52.8 tok/s |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf` | Apache 2.0 | Dense `Qwen2ForCausalLM`, 24L, `151,936` | None | **289.7 MB** (8 shards) / `945 MB` | `483.0 MB` | MLC: `23.2 s` / `30.9 s` | **Lightest general fallback.** No `<think>` template risk; smallest download and lowest VRAM |
| `Qwen/Qwen2.5-Coder-0.5B-Instruct` | `ea3f2471cf1b` | Apache 2.0 | Dense `Qwen2ForCausalLM`, 24L, `151,936` | None | **289.7 MB** (8 shards) / `945 MB` | `554.9 MB` | MLC: `23.2 s` / `30.9 s` | **SQL-only specialist fallback** if Text-to-SQL is chosen |
| `Qwen/Qwen3.5-0.8B` | `2fc06364715b` | Apache 2.0 | **VLM** `Qwen3_5ForConditionalGeneration`, hybrid `18 linear_attention + 6 full_attention`, `248,320` | OFF | `447.2 MB` (11 shards) / `1,629 MB` | `582.8 MB` (`ONNX-OPT` decoder + embed) | MLC: `35.8 s` / `47.7 s` | **Defer / avoid first.** Incompatible with `transformers 4.57.3` in [mvp-resources.md](mvp-resources.md); WebLLM `0.2.89` measured ~21.3 tok/s in third-party benchmarks (`<32 tok/s` decode budget); ONNX needs custom `ONNX-OPT` + `num_logits_to_keep` |

### Runtime & training catches discovered

1. **WebLLM `0.2.89` natively supports non-thinking & timing breakdown:** Confirmed directly in `@mlc-ai/web-llm@0.2.89/lib/index.js`: `extra_body: { enable_thinking: false, enable_latency_breakdown: true }` prepends `<think>\n\n</think>\n\n` and returns prefill/decode/TTFT telemetry. WebLLM also ships precompiled `*_cs1k-webgpu.wasm` libraries, avoiding custom TVM/WebGPU shader compilation after LoRA merge.
2. **Avoid `onnx-community/Qwen3-0.6B-ONNX` `q4` (`919.1 MB`):** At 75% TCP efficiency over 100 Mbps, download alone takes `98.0 s`, violating the `≤90 s` cold-load gate before initialization or shader compilation.
3. **Training codebase catches (`pt_agent/`):**
   - `pt_agent/model.py` (`encode_prompt`, `encode_target`) currently binds the legacy `search_hotel` tool and does **not** pass `enable_thinking=False` to `apply_chat_template`. Using `Qwen3-0.6B` without `enable_thinking=False` will train or generate `<think>` tokens and blow the latency gate.
   - `pt_agent/model.py` defaults to `load_in_4bit=True` (QLoRA). For a `0.5B–0.6B` student on a 24 GB GPU, **BF16 LoRA** uses ~2–3 GB VRAM, trains faster, and avoids QLoRA dequantization drift when verifying merged FP16 quality before 4-bit browser export.
   - `configs/experiment.yaml`, `pt_agent/data.py`, `pt_agent/scoring.py`, and `pt_agent/api_eval.py` remain coupled to the legacy hotel task and must be abstracted behind the five task interfaces in [distilled-local-specialist.md](specs/distilled-local-specialist.md) before E1/E2.

---

## 4. Empirical E0 candidate comparison (50 dev cases each)

All base-student measurements below were run on `2026-12-26` using pinned `onnx-community/Qwen3-0.6B-ONNX` (`79346d370dfa`, `cpu-int4-kld-block-128`, greedy decoding, `enable_thinking=False`) on train/dev cases only (holdouts untouched). Hardware was a 4-vCPU Linux CPU VM — **accuracy and token counts are valid measurements; latency is NOT reference-device latency.**

| Dimension | 1. Structured Extraction (`LiquidAI/structured-extraction`) | 2. Text-to-SQL (`check_sql_mvp` + `gretelai`) | 3. Context-Grounded QA (`rajpurkar/squad_v2`) | 4. Educational Hints (`mbpp` + Pathion source) |
| --- | --- | --- | --- | --- |
| **Data rights & PII** | **Apache 2.0**, 6,000 train + 500 `test` + 300 `test_unseen`, 100% synthetic fictional, zero PII | Synthetic shop fixture (in-repo) + `gretelai/synthetic_text_to_sql` (**Apache 2.0**, 100K) | **CC BY-SA 4.0**, 130K train / 11.8K val (Wikipedia; contamination risk) | `mbpp` **CC BY 4.0** (no gold hints; requires authoring/distilling hints + buggy attempts) |
| **Measured input tokens (`Qwen3-0.6B` tok, n=50)** | Uncompacted full schema: med `819.5`, p95 `1,317` (`0% ≤512`). **Compact 5-field:** med `460.5`, p95 `605` (`60% ≤512`; further reducible with `≤1,200`-char docs) | med `141.5`, p95 `266`, max `268` (**`100% ≤512`**) | med `195.5`, p95 `348`, max `426` (**`100% ≤512`**) | `mbpp` prompt+code+test: med `141.0`, p95 `221` (`100% ≤512`) |
| **Measured gold output tokens (`Qwen3-0.6B` tok, n=50)** | Uncompacted 10-field: med `133`, p95 `204` (`0% ≤64`). 5-field minified: med `57`, p95 `121` (`78% ≤64`). **4-field minified:** med **`44.0`**, p95 **`62`** (**`96% ≤64`**) | med `19.5`, p95 `40`, max `62` (**`100% ≤64`**) | med `4.0`, p95 `6`, max `9` (**`100% ≤64`**) | Unmeasured gold; Pathion typical hints ran ~100–200 tok (`2.45–4.60 s` on ORT-WebGPU) |
| **Measured base `Qwen3-0.6B` 4-bit score (n=50)** | Compact 5-field: **`1/50 (2.0%)`** strict clean JSON (`2/50` incl. fenced), valid JSON `23/50 (46%)`, field acc `55/250 (22.0%)`, `29/50` truncated | **`12/50 (24.0%)`** EX (`6/20` clean shop, **`0/10` legacy shop**, `6/20` cross-schema), `3/50` truncated | **`17/50 (34.0%)`** strict EM (`1/25 = 4%` answerable EM, `4/25` lenient, `16/25 = 64%` unanswerable; `15+/25` false abstentions, `9/25` hallucinations) | Not auto-scored (requires blinded human rubric) |
| **Published fine-tuned small-model evidence** | `LiquidAI` cookbook (LoRA completion-only SFT on same dataset, 16 languages, 10 fields): valid JSON `70%→100%`, field acc `29.3%→97.7%` (seen) / `96.6%` (unseen), all-10 EM `81%`/`74%` (`0.977^4 ≈ 91.1%` projected for 4 fields — unmeasured at `0.6B`) | `SLM-SQL` (arXiv:2507.22478, `0.5B`, 916K rows): `51.5%` single-pass BIRD dev; `73.5%` Spider test *with 16+8 voting*. `≥90%` realistic only on narrow single-schema scope | `saitejaalasyam/qwen2.5-0.5b-grounded-sft` (SQuAD 2.0 LoRA SFT + RLOO): base `41.0%` → SFT **`55.0%`** → RLOO `47.5%` strict acc | Pathion (`Qwen3.5-0.8B`, 5,194+ hints, 46 runs): **`0.62 → 0.83` at `pass@8`** (not `≥90%` pass@1); placebo scored `0.89` vs real `0.74` |
| **Verifier & isolation** | Pure JS/Python JSON parser + schema + exact/normalized fields. **26/26 boundary checks passed.** No OS sandbox needed | DuckDB + DuckDB-WASM parity verified (`1.6 ms` warm). **Blocker:** SQL GRPO requires Bubblewrap, which **fails inside unprivileged Docker GPU pods** (nested namespace denial) | Span EM + abstention check; suffers span-boundary ambiguity (`"top 11 week"` vs `"week 11"`) | Gameable prose rubric; requires two-head executable solver or double human review |
| **Independent teacher score (n=50)** | **UNMEASURED** (pending API key; run `scripts/run_e0_teacher.py`) | **UNMEASURED** (pending API key) | **UNMEASURED** (pending API key) | **UNMEASURED** (and requires human grading) |
| **Review workload (760 → 5,260 pairs)** | **Low–Medium:** deterministic schema/field diffs catch errors automatically; spot-audit teacher/gold disagreements | **Medium:** execution equivalence misses semantic bugs on coinciding fixtures (constant-answer check caught one); semantic SQL review needed | **Medium–High:** must verify paraphrases, span boundaries, and counterfactual grounding | **Disqualifying:** double-review + adjudication of prose hints exceeds 2-week budget |
| **Recommendation** | **#1 Primary candidate (with 4-field minified contract)** | **#2 Alternative / second-task smoke test (bounded clean schema only)** | **Reject for ≥90% gate** | **Disqualify for 2-week MVP** |

### Why Compact Structured Extraction leads on measured evidence

1. **Concrete failure modes are ideal distillation targets:** Inspecting raw `Qwen3-0.6B` outputs showed the untrained model fails for clean, learnable reasons: pretty-printing markdown fences (causing `29/50` truncations), keeping honorifics (`"Dr. Priya Raman"`), pulling email-header timestamps instead of event dates, slash-formatted dates (`"2024/10/23"`), and stringified numbers (`"12"`).
2. **Schema compaction is mandatory and proven:** Raw 10-field schemas had `0%` of cases within `≤512` input or `≤64` output tokens. Compressing to a **4-field minified JSON contract** (`separators=(",",":")`, short field list, docs `≤1,200` chars) brought gold outputs to **median `44.0` / p95 `62` tokens (`96% ≤ 64`)**, matching the 32 tok/s decode latency budget.
3. **Zero sandbox friction on `<US$20` cloud GPUs:** Unlike SQL GRPO (which fails closed when Bubblewrap nested namespaces are denied inside standard RunPod/Vast.ai Docker containers), JSON extraction requires zero code execution.
4. **Built-in challenge generalization:** `LiquidAI/structured-extraction` ships 300 rows across 5 completely unseen document types (`test_unseen`), directly testing schema generalization without leaking training doc types.
5. **Natural fit for optional GRPO:** Field-level exact accuracy + strict JSON/key validity + `null` abstention yields a dense, deterministic, non-gameable reward signal if SFT leaves headroom.

---

## 5. Cost, teacher authorization, and infrastructure audit

- **Teacher distillation authorization check:** OpenAI Terms of Service restrict using outputs to build competing models. Using an open-weight teacher served over an OpenAI-compatible API (e.g., `deepseek-v4-pro` or `qwen4-max` on Alibaba Cloud Model Studio Singapore, or verifying licensed open datasets directly) avoids ToS conflict.
- **Measured token-cost arithmetic (assuming ~350 input / 60 output tokens per call, verified Dec 2026 rates):**
  - **E0 teacher pilot** (`3 × 50 = 150` calls = `0.061M` combined tokens): **`$0.00`** on DashScope Free Quota (1M free tokens/model, 90 days) · **`$0.10–$0.12`** paid DashScope · **`$0.18`** on GPT-4.1 (`$2/$8` per 1M).
  - **Initial 760 accepted pairs at 60% yield + 180 independent evals** (`1,447` calls = `0.593M` combined tokens): **`$0.00`** inside DashScope 1M free quota · **`$1.01–$1.15`** paid DashScope · **`$1.71`** on GPT-4.1.
  - **Maximum ceiling (5,260 pairs at 60% yield + 180 evals)** (`8,947` calls = `3.67M` combined tokens): **`$2.11`** (`qwen3.7-plus` / `gpt-4.1-mini`) · **`$6.26–$7.11`** (`deepseek-v4-pro` / `qwen4-max`) · **`$10.56`** (`gpt-4.1`).
- **GPU budget (`<US$20`, plan `≤US$18`):** At verified Dec 2026 rates, RunPod RTX 4090 (`$0.34/hr`) buys **52.9 hrs** and Vast.ai RTX 4090 median (`$0.46/hr`) buys **39.1 hrs** within `$18` — ample for BF16 LoRA SFT, error-focused augmentation, optional GRPO, and FP16/4-bit export of a `0.5B–0.6B` student.
- **Baseline workspace verification (completed `2026-12-26`):**
  - Core repo unit tests: `tests/test_core.py` and `tests/test_api_eval.py` passed (`10 passed in 0.07s`).
  - Existing SQL probes: `python -m scripts.check_sql_mvp` reproduced exact SHA-256 fixture hashes and `[19, 19, 18]` constant-answer mutation counts in [sql-slm-mvp-smoke.json](sql-slm-mvp-smoke.json).
  - Verifier negative/boundary stress tests: **26/26 passed** (duplicate JSON keys, fenced wrappers, extra prose, bool-as-int, `"null"` string vs `null`, missing/extra keys, multi-statement SQL injection, `read_text` external file denial, `= NULL` trap, QA hallucination and false abstention).

---

## 6. Checklist §1 readiness status and required next actions

| Checklist §1 item | Status | Remaining blocker / action |
| --- | --- | --- |
| 1. Pilot up to 3 candidates (50 dev cases each) | **Partial** | Base student, token lengths, rights, verifiers, and costs measured. **Run independent teacher** via `scripts/run_e0_teacher.py` to fill teacher accuracy (verify teacher `≥93%`). |
| 2. Select task from evidence & write task contract | **Pending** | Freeze **Compact 4-Field Structured Extraction** (or Bounded Shop SQL) after teacher pilot & WebGPU check. |
| 3. Freeze wording, edge cases & challenge types | **Pending** | Lock 4-field schema rules, doc-length cap (`≤1,200` chars), `null` rate, and `test_unseen` / noisy-text challenge splits. |
| 4. Pin teacher, 0.5B–0.8B student & actual WebGPU completion | **Partial** | Student SHAs & WebLLM `0.2.89` artifacts pinned. **Run [webgpu-smoke.html](webgpu-smoke.html) on Apple M2 Chrome + Safari** to record actual WebGPU base completion & latency. |
| 5. Record joint gate | **Ready** | Fixed across spec & checklist (`≥90%` primary/challenge, `≤3 pp` teacher gap, warm med `≤2 s`, p95 `≤3 s`, cold med `≤90 s`). |
| 6. Define exact correctness / rubric & negative tests | **Partial** | Deterministic extraction, SQL, and QA verifiers passed 26/26 stress tests; freeze final task scorer once task is signed off. |

### Exact commands to clear the two remaining §1 gates

1. **Independent teacher E0 pilot** (uses frozen train/dev manifest `docs/e0-pilot-manifest.json`, SHA-256 `f05afd81943389a8...`):
   ```sh
   export DASHSCOPE_API_KEY="sk-..."   # standard API key (not sk-sp- coding plan)
   python3 scripts/run_e0_teacher.py \
     --base-url https://dashscope-intl.aliyuncs.com/compatible-mode/v1 \
     --model qwen4-max \
     --api-key-env DASHSCOPE_API_KEY
   ```
   *(Or pass `--base-url https://api.openai.com/v1 --model gpt-4.1 --api-key-env OPENAI_API_KEY` if authorized.)*
2. **Actual Apple M2 Chrome + Safari WebGPU base completion:**
   ```sh
   python3 -m http.server 8000 --directory docs
   # Open http://localhost:8000/webgpu-smoke.html in foreground Chrome and Safari on Apple M2 (16 GB),
   # run Qwen3-0.6B-q4f16_1-MLC (and Qwen2.5-0.5B-Instruct-q4f16_1-MLC), and save the JSON receipts.
   ```
