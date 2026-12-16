# 05 — Eval harness spec

One harness evaluates every model, checkpoint and precision. If two numbers in the results tables came from different code paths, they are not comparable.

## Principles

1. **The harness renders prompts, not the server.** It builds the prompt string with `prompt.render_prompt()` (Qwen3 chat template, thinking off) and sends it to a plain completions endpoint. vLLM and `llama-server` therefore receive byte-identical prompts.
2. **Greedy decoding.** Temperature 0, repetition penalty 1.0, max 768 new tokens, stop at `<|im_end|>`. The penalty is sent explicitly because `llama-server` defaults to 1.1, which changes even greedy output.
3. **Every run writes files.** Nothing lives only in a notebook's output.

## Backends

| Backend | Where | How |
| --- | --- | --- |
| `openai` | Laptop or Kaggle | HTTP `POST {base_url}/completions` (OpenAI-compatible). Works with `vllm serve` and `llama-server`. |
| `hf` | Kaggle | In-process `transformers` batched `generate`. Fallback when vLLM won't install on a T4. Slower but dependable. |
| `vllm` (optional) | Kaggle | In-process `vllm.LLM`. Fastest when it works. Also used to score LoRA checkpoints. |

All backends return `Generation(text, finish_reason, latency_s)`. The harness counts `completion_tokens` itself by re-tokenizing `text` with the base tokenizer, for every backend. Server `usage` fields are not used: they disagree on whether the EOS token counts, and re-tokenizing gives the same count the training length reward uses (`04-rewards-spec.md`). `finish_reason == "length"` means truncated.

For the `openai` backend send requests one at a time when measuring latency (native benchmarks), and with modest concurrency (for example 4) when measuring accuracy only.

## CLI

```bash
python scripts/run_eval.py \
  --backend openai --base-url http://localhost:8080/v1 \
  --model-name pr-0.6b-runB-Q4_K_M \
  --tokenizer Qwen/Qwen3-0.6B \
  --dataset gsm8k --split test --subset test200 \
  --max-tokens 768 --concurrency 1 \
  --out results/quant/pr-0.6b-runB-Q4_K_M
```

| Flag | Meaning |
| --- | --- |
| `--backend` | `openai`, `hf` or `vllm` |
| `--base-url` | For `openai`; e.g. `http://localhost:8000/v1` (vLLM) or `http://localhost:8080/v1` (llama-server) |
| `--model-path` | For `hf` / `vllm`: HF repo or local path; for LoRA checkpoints also `--adapter-path` |
| `--model-name` | Label written into `summary.json` |
| `--tokenizer` | Tokenizer for rendering prompts and counting tokens. Always the base model's tokenizer. |
| `--dataset` / `--split` / `--subset` | `gsm8k` / `train`, `test` / `val`, `val200`, `test500`, `test200` or `all` |
| `--limit` | Debug only: first N problems |
| `--max-tokens` | Default 768 |
| `--concurrency` | Parallel requests for `openai` |
| `--out` | Output folder |

## Outputs

`<out>/predictions.jsonl`, one line per problem:

```json
{"id": 17, "question": "...", "gold": 18.0, "completion": "...", "pred": 18.0,
 "correct": true, "format_ok": true, "completion_tokens": 143,
 "finish_reason": "stop", "latency_s": 2.31}
```

`<out>/summary.json`:

```json
{
  "model_name": "pr-0.6b-runB-Q4_K_M",
  "backend": "openai",
  "dataset": "gsm8k", "split": "test", "subset": "test200", "limit": null, "n": 200,
  "accuracy": 0.705, "stderr": 0.032,
  "mean_completion_tokens": 151.2, "median_completion_tokens": 139,
  "pct_truncated": 0.5, "pct_unparseable": 1.0, "pct_format_ok": 98.5,
  "median_latency_s": 4.1,
  "max_tokens": 768, "temperature": 0.0,
  "git_commit": "abc1234", "timestamp": "2026-12-18T21:04:00+05:30",
  "notes": ""
}
```

`stderr = sqrt(p(1 − p) / n)`.

## Which subsets to run when

| Situation | Subset | Backend |
| --- | --- | --- |
| Baseline (sprint) | `test500` + `val` | `hf` or `vllm` on Kaggle |
| Choosing a checkpoint | `val` (500) | `vllm` with LoRA, or `hf` |
| Final FP16 numbers | `test500` (sprint), `test` (Milestone 2) | Kaggle |
| GGUF Q8_0 / Q4_K_M accuracy | `test200` | `openai` → `llama-server` on the laptop, or llama.cpp CUDA build on Kaggle |
| Native latency | 50 problems from `test200` | `openai`, concurrency 1 |

For the quantization comparison, also run FP16 on `test200` so all precisions share the same 200 problems.

## Sanity checks built into the harness

- Print the first rendered prompt in full at the start of every run.
- Fail loudly if more than 20% of *finished* answers are unparseable (prompt or template mismatch, not a model problem). Changed Dec 16: Run A checkpoints truncate 22-58% of greedy answers at 768 tokens, which tripped the old all-answers guard although no finished answer lacked an ANSWER line; truncation is reported as `pct_truncated` instead.
- When comparing Q8_0 to FP16 on the same subset, the first 20 completions should be nearly identical. If not, the prompt or chat template differs between backends.

## Summaries

`scripts/summarize_results.py` walks `results/**/summary.json` and regenerates the tables between `<!-- BEGIN:... -->` and `<!-- END:... -->` markers in `docs/11-results.md`. It never edits text outside the markers, and skips runs made with `--limit` (debug runs).

## Milestone 2 additions

- `--dataset math500`: `\boxed{}` prompt variant and `math-verify` grading (`answer_math.py`).
- `--dataset gsm8k_perturbed`: problems from `scripts/make_perturbed.py` (same structure, changed numbers, recomputed answers). Build it from `test` problems whose solutions are simple arithmetic; check every recomputed answer by hand-written code, not by an LLM.
