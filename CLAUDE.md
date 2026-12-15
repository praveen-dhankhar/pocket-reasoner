# CLAUDE.md — Pocket Reasoner

Instructions for Claude Code working in this repository. Read this file first, then the spec in `docs/` for whatever task you are on.

## What this project is

Pocket Reasoner trains a small Qwen3 model with **GRPO** (reinforcement learning with verifiable rewards) to solve grade-school math with short, checkable reasoning. Then it quantizes the model and runs it fully offline: natively with **llama.cpp** on a laptop CPU, and in the browser with **WebLLM** (WebGPU) on laptops and phones.

The research question: *can RL make a small model both more accurate and more concise, and does that gain survive 4-bit quantization?*

The owner is a student building this for their portfolio. They must be able to explain every design choice in an interview. That shapes how you work (see "Working style").

## Milestones

- **Milestone 1 (sprint, target Sat Dec 19, 2026):** Qwen3-0.6B. Baseline, GRPO Run A, short Run B, merge, GGUF Q8_0 + Q4_K_M, MLC build, live WebLLM demo, laptop llama.cpp numbers, README with results.
- **Milestone 2 (later):** Qwen3-1.7B, ablations, MATH-500, perturbed-problem robustness set, Q6_K/Q3_K_M/Q2_K, phone numbers from friends, write-up.

The day-by-day task list is `docs/10-sprint-plan.md`. Work from it.

## Spec index (`docs/`)

| File | Read it when |
| --- | --- |
| `00-overview.md` | Always, once: goal, hypothesis, scope, success measures |
| `01-requirements.md` | Setting up environments, accounts, secrets |
| `02-architecture.md` | Creating files: repo layout, module boundaries, naming |
| `03-prompt-and-data-spec.md` | Anything touching prompts, datasets, splits, answer parsing |
| `04-rewards-spec.md` | Writing or changing reward functions and their tests |
| `05-eval-harness-spec.md` | Building or running evaluation |
| `06-training-spec.md` | GRPO training, Kaggle notebooks, checkpoints |
| `07-export-spec.md` | Merging LoRA, GGUF, MLC, Hugging Face uploads |
| `08-web-demo-spec.md` | The WebLLM browser demo |
| `09-native-benchmarks-spec.md` | llama.cpp speed and memory measurements |
| `10-sprint-plan.md` | Deciding what to do next |
| `11-results.md` | Recording numbers (results tables live here) |
| `12-risks-and-troubleshooting.md` | Something is broken or looks wrong |
| `13-reading-list.md` | Explaining a concept; citing sources |

## Hard rules

1. **One prompt, one parser.** The prompt template lives only in `src/pocket_reasoner/prompt.py`; answer parsing only in `src/pocket_reasoner/answer.py`. Training, eval, export checks and the web demo all use the exact same prompt text. Never copy the template into another file; import it (the web demo mirrors it in `web/src/prompt.ts`, and a test checks the two match).
2. **Tests before GPU time.** `pytest -q` must pass before you generate or push any training notebook. Reward and parser bugs waste hours of GPU.
3. **Never tune on test data.** Choose checkpoints, learning rates, budgets and anything else on the validation split (`data/splits/gsm8k_val_ids.json`). The GSM8K test split is for final reporting only.
4. **Check library APIs before writing code.** Unsloth, TRL, vLLM, WebLLM, MLC LLM and llama.cpp change often. Before writing code against them, check current docs (use Context7 if available, or the links in `docs/13-reading-list.md`). If the docs disagree with a spec in `docs/`, follow the library and tell the owner what changed.
5. **GPU work runs on Kaggle (or Colab).** Assume the laptop has no NVIDIA GPU. Training and large evals go in notebooks under `training/kaggle/`; everything else runs locally.
6. **No secrets in git.** Hugging Face and W&B tokens come from environment variables locally and Kaggle Secrets in notebooks. `.env` is git-ignored.
7. **Every result is a file.** Each eval writes `predictions.jsonl` + `summary.json` under `results/`. Tables in `docs/11-results.md` are regenerated from those files by `scripts/summarize_results.py`, never typed by hand.
8. **Don't change specs silently.** If a spec in `docs/` is wrong or a decision changes, update the doc in the same change and say so.

## Working style

- Do one task from `docs/10-sprint-plan.md` at a time. Tick its box when its acceptance check passes.
- After each task, explain in chat in 3–6 bullets **what you built and why** (which paper or doc section justifies a setting). The owner is learning from this.
- Put a short "why" comment next to every non-obvious setting (e.g. `loss_type="dr_grpo"  # removes GRPO length bias, Dr. GRPO paper; see docs/06`).
- Prefer small, readable code over clever abstractions. Few dependencies.
- When something fails on Kaggle, read the full log before changing code. Check `docs/12-risks-and-troubleshooting.md` first.
- Ask the owner before: spending money (renting GPUs), making a repo or model public, or changing the model, prompt format or reward definitions.

## Common commands

```bash
# local env (laptop): tests, eval client, data prep
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q

# make the fixed data splits (run once, commit the JSON files)
python scripts/make_splits.py

# evaluate against an OpenAI-compatible server (vLLM or llama-server)
python scripts/run_eval.py --backend openai --base-url http://localhost:8080/v1 \
  --model-name pr-0.6b-runB-Q4_K_M --tokenizer Qwen/Qwen3-0.6B \
  --dataset gsm8k --split test --subset test200 --out results/quant/pr-0.6b-runB-Q4_K_M

# rebuild results tables
python scripts/summarize_results.py

# push and run a Kaggle notebook, then fetch its outputs
kaggle kernels push -p training/kaggle/run_a
kaggle kernels status <kaggle-user>/pocket-reasoner-run-a
kaggle kernels output <kaggle-user>/pocket-reasoner-run-a -p results/runs/pr-0.6b-runA/kaggle_output

# web demo
cd web && npm install && npm run dev
```

## Naming conventions

- Models: `pr-<size>-<run>[-<quant>]`, e.g. `pr-0.6b-runA`, `pr-0.6b-runB-Q4_K_M`.
- Hugging Face repos: `<hf-user>/pocket-reasoner-0.6b-runB` (merged FP16), `...-runB-GGUF`, `...-runB-q4f16_1-MLC`.
- Result folders: `results/<kind>/<model-name>/` where kind is `baselines`, `runs`, `quant`, `native` or `web`.
