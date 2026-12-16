# Pocket Reasoner

A 0.6B-parameter model that solves grade-school math in your browser, offline. Qwen3-0.6B trained with reinforcement learning (GRPO) to be **more accurate and more concise**, quantized to 4 bits, and run with llama.cpp on a laptop CPU and with WebLLM on WebGPU.

**Demo:** _link after deploy (T17)_ · **Specs and lab notes:** [`docs/`](docs/) · **All numbers:** [`docs/11-results.md`](docs/11-results.md)

## Result

Reinforcement learning took Qwen3-0.6B from 43.4% to 69.2% on GSM8K (test500). Adding a length reward (Run B) made answers 25% shorter than plain GRPO (Run A) **and** more accurate, mostly by removing answers that rambled until they were cut off.

<!-- BEGIN:headline -->
| Model | GSM8K test500 accuracy | Mean answer tokens | % cut off at 768 |
| --- | --- | --- | --- |
| Qwen3-0.6B (base) | 43.4 ± 2.2 | 103 | 0.8 |
| Run A: GRPO | 65.8 ± 2.1 | 410 | 19.8 |
| Run B: GRPO + length reward | 69.2 ± 2.1 | 309 | 7.8 |
<!-- END:headline -->

Greedy decoding, thinking mode off, 768-token cap, FP16. Checkpoints were chosen on a separate validation split; the test split was used only for these final numbers.

- **Run A:** GRPO with a correctness reward and a small format reward, 250 steps.
- **Run B:** Run A plus 120 steps with a length reward (no penalty up to 256 tokens). On validation it is ahead of Run A on short, medium and long problems alike ([step split](results/runs/pr-0.6b-runB/step_split_val.md)), so the shorter answers did not come from giving up on hard problems.

## Does it survive 4-bit quantization?

Mostly. At 8 bits every model is within noise of FP16. At 4 bits (Q4_K_M, 378 MB) Run B loses 4.5 points but stays the best model and keeps its short answers (308 tokens vs Run A's 442); Run A loses 6.5 and base 8. Error bar is about ±3.4 points on 200 problems.

Same 200 test problems at each precision. FP16 is the PyTorch model; Q8_0 and Q4_K_M are llama.cpp GGUF files served by `llama-server`.

<!-- BEGIN:quant -->
| Build | File size (MB) | Base acc. | Run A acc. | Run B acc. | Run B mean tokens |
| --- | --- | --- | --- | --- | --- |
| FP16 | 1143 | 41.0 | 64.5 | 67.0 | 302 |
| Q8_0 | 610 | 39.0 | 63.0 | 69.5 | 294 |
| Q4_K_M | 378 | 33.0 | 58.0 | 62.5 | 308 |
| MLC q4f16_1 (browser, 5 samples) |  |  |  |  |  |
<!-- END:quant -->

## On-device speed

Laptop numbers are an Apple M2 CPU with 4 threads (llama.cpp built CPU-only, so it is the same code path phones run). Browser numbers come from the demo's **Run benchmark** button.

<!-- BEGIN:ondevice -->
| Device | Runtime | Build | Prefill tok/s | Decode tok/s | Median time to answer (s) | Peak RAM (MB) | Accuracy (50) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Laptop | llama.cpp CPU, 4 threads | base Q4_K_M |  |  |  |  |  |
| Laptop | llama.cpp CPU, 4 threads | Run A Q4_K_M |  |  |  |  |  |
| Laptop | llama.cpp CPU, 4 threads | Run B Q4_K_M |  |  |  |  |  |
| Laptop | llama.cpp CPU, 4 threads | Run B Q8_0 |  |  |  |  |  |
| Laptop | Browser WebGPU | Run B MLC q4f16_1 | — |  |  |  | — |
| Friends' phones | Browser WebGPU | Run B MLC q4f16_1 | — |  |  |  | — |
<!-- END:ondevice -->

## How it works

1. **Prompt and grading** ([`docs/03`](docs/03-prompt-and-data-spec.md)): one prompt template and one answer parser, shared by training, evaluation and the web demo (a test checks the browser copy matches).
2. **Rewards** ([`docs/04`](docs/04-rewards-spec.md)): correctness 1.0, format 0.2, and for Run B a length penalty of up to 0.5 beyond 256 tokens, only on correct answers.
3. **Training** ([`docs/06`](docs/06-training-spec.md)): TRL `GRPOTrainer` with Unsloth, LoRA rank 32 on all projections, Dr. GRPO loss (no length bias), no KL term, truncated completions masked (DAPO). Free Kaggle T4 GPUs.
4. **Export** ([`docs/07`](docs/07-export-spec.md)): LoRA merged in fp32 and saved FP16 (checked: 50/50 identical answers vs. the unmerged adapter), then llama.cpp GGUF (f16, Q8_0, Q4_K_M) and MLC q4f16_1 for WebLLM, reusing WebLLM's prebuilt Qwen3-0.6B WebGPU library.
5. **Evaluation** ([`docs/05`](docs/05-eval-harness-spec.md)): every run writes `predictions.jsonl` + `summary.json` under [`results/`](results/); the tables above are regenerated from those files by `scripts/summarize_results.py`.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" && pytest -q

# GPU steps run as Kaggle script kernels (no secrets needed), e.g.
kaggle kernels push -p training/kaggle/run_a          # then run_b, eval_checkpoints, merge, final_eval, mlc

# laptop: GGUF export, accuracy and speed
scripts/export_gguf.sh build/pr-0.6b-runB pr-0.6b-runB
scripts/eval_gguf.sh build/gguf/pr-0.6b-runB-Q4_K_M.gguf pr-0.6b-runB-Q4_K_M
scripts/bench_native.sh build/gguf/pr-0.6b-runB-Q4_K_M.gguf pr-0.6b-runB-Q4_K_M
python scripts/summarize_results.py

# web demo
cd web && npm install && npm run dev                  # see web/README.md
```

The order of work, with every decision and what went wrong, is in [`docs/10-sprint-plan.md`](docs/10-sprint-plan.md), [`docs/11-results.md`](docs/11-results.md) and [`docs/12-risks-and-troubleshooting.md`](docs/12-risks-and-troubleshooting.md).
