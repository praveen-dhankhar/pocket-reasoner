# Kaggle versions that worked

Libraries change fast (CLAUDE.md rule 4). Record what actually ran, so a later break can be diffed against it.

## Eval env: Kaggle image as shipped (env_check, Dec 16 2026, commit d50ab71)

- GPU: 2 x Tesla T4, 15360 MiB, driver 580.178.04 (`machine_shape: NvidiaTeslaT4`)
- python 3.13.16
- torch 2.11.0+cu130 (CUDA 13.0)
- transformers 5.20.2
- datasets 4.8.5
- `run_eval.py --backend hf --limit 5` on val: wrote predictions.jsonl + summary.json (accuracy 0.4, 1/5 truncated at 768)

## Training env: `install_train.sh` (smoke run)

Smoke run passed (Dec 16 2026, smoke kernel version 3): 10 steps, ~2.5 s/step after a
43 s first step (batch 4 x 256 tokens, 1 T4, no vLLM: `fast_inference` resolved to False).

- torch 2.11.0+cu130 (Kaggle's, kept)
- transformers 5.15.1, trl 1.13.0 (pinned by `install_train.sh`)
- unsloth 2026.12.9, unsloth_zoo 2026.12.7 (from git, not pinned: if a later run breaks, pin these)
- peft 0.21.2, accelerate 1.15.0, datasets 4.8.5
- Trainable LoRA parameters: 20,185,088 of 616,235,008 (3.28%); adapter checkpoint 81 MB + 40 MB optimizer

## MLC conversion env (`mlc` kernel v6, Dec 16, T4 x2)

- mlc-llm-nightly-cu130 0.26.dev6, mlc-ai-nightly-cu130 0.26.dev246
- apache-tvm-ffi 0.1.13 (pinned: 0.1.16 segfaults in `tvm::ffi::ReprPrint`, docs/12)
- Run B q4f16_1: 596,049,920 params, 336 MB, peak RAM 1.1 GB; context 40960, prefill 2048, template qwen3
