# Project history

## 1. Multilingual hotel tool-calling (`pt-agent-llm`)

The repository started as `pt-agent-llm`, an experiment in European Portuguese hotel-availability tool calls with English and Traditional Chinese controls (30 pilot scenarios). The earlier Python training, evaluation, and Bubblewrap sandbox harness remains in `pt_agent/`, `scripts/`, and `tests/`, documented by [data/README.md](data/README.md), [eval/README.md](eval/README.md), [minimind-training-adoption.md](docs/specs/minimind-training-adoption.md), and [sandboxed-rollout-execution.md](docs/specs/sandboxed-rollout-execution.md).

## 2. Macau standalone small-model business research

Six Macau workflows (hospitality credit/invoicing, MICE quotation, reservation changes, financial compliance, public tender pre-checks, and GBA/Lusophone customs) were evaluated under a standalone SFT+GRPO offer. Simulated buyer reviews rejected the modeled offers because existing staff/software, low transaction volume, or integration costs outweighed savings. Full proposals, evidence, and reviews are preserved in Git at commit `1729852`.

## 3. Distilled local browser specialist MVP & E0 direction check

A subsequent direction targeted a 0.5B–0.8B browser-hosted specialist (`≥90%` primary and challenge success, `≤3 pp` behind teacher, warm median `≤2 s` / p95 `≤3 s` on Apple M2, `<US$20` GPU). Feasibility checks verified:
- DuckDB / DuckDB-WASM parity (`1.6 ms` warm) and outer-host Bubblewrap isolation on synthetic SQL fixtures;
- Hugging Face 0.5B–0.8B model revisions and WebLLM `0.2.89` 4-bit artifact sizes (`Qwen3-0.6B-q4f16_1-MLC` at `351.5 MB`);
- 50-case `E0` base-student pilots (`Qwen3-0.6B` 4-bit ONNX, greedy, non-thinking) across Compact Structured Extraction (`1/50` strict clean JSON, `55/250` field accuracy), Text-to-SQL (`12/50` EX), and Context-Grounded QA (`17/50` strict EM), plus 26/26 verifier boundary tests.

No model training, independent teacher `E0` run, or Apple M2 WebGPU run was executed. The full specification, checklist, resource record, E0 manifest/results, teacher runner, and WebGPU smoke harness are preserved in Git at commit `dc652d9`.

## 4. Current direction

Pivoted to following the Hugging Face [Training Agents Course](https://huggingface.co/learn/training-agents-course/unit0/introduction) for a structured end-to-end model post-training pipeline (evaluation, SFT on traces, distillation, GRPO, multi-turn RL environments, and async harness training).

## Engineering lessons carried forward

- Keep translations, paraphrases, and shared sources grouped when splitting data; freeze held-out tests and select on validation.
- Track strict task success separately from shaped reward, inspect raw failures, and keep scoring data outside the model's execution environment.
- Report actual measurements separately from targets and reference claims, with pinned model revisions, seeds, commands, and spend.
