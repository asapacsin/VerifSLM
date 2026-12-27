# pt-agent-llm

Following the Hugging Face [Training Agents Course](https://huggingface.co/learn/training-agents-course/unit0/introduction) as the model post-training pipeline.

## Pipeline roadmap (Units 0–7)

| Unit | Topic | Focus |
| --- | --- | --- |
| 0 | Welcome & setup | Onboarding, HF Jobs CPU smoke check |
| 1 | Foundations | Reading agent traces, evaluating base `Qwen/Qwen3-1.7B` on Python code-execution tasks |
| 2 | SFT on agent traces | Supervised fine-tuning from teacher traces (LoRA / full) |
| 3 | Distillation | On-policy distillation from a teacher |
| 4 | RL with GRPO | Outcome-scored GRPO and Fundamentals certificate evaluation (held-out MBPP) |
| 5 | RL environments | Multi-turn GRPO over data-analysis episodes |
| 6 | Harnesses & scale | Async GRPO with per-rollout sandboxes through a real agent harness |
| 7 | Final project | Train `Qwen/Qwen3.5-2B` on data-analysis tasks for Final certificate evaluation |

## Repository pointers

- [Project direction](AGENTS.md)
- [Experiment log](EXPERIMENTS.md)
- [Project history](HISTORY.md) (prior hotel tool-calling, Macau research, and distilled browser specialist work preserved in Git)
