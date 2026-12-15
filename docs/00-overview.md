# 00 — Overview

## One-line summary

Train Qwen3 with GRPO to solve grade-school math with short, checkable reasoning, quantize it to 4-bit, and run it fully offline with llama.cpp on a laptop and with WebLLM in any WebGPU browser, including phones.

## The question

> Can reinforcement learning make a small model both **more accurate** and **more concise**, and does that gain **survive 4-bit quantization**?

Why this is worth asking:

- [Quantization Hurts Reasoning? (Liu et al., 2025)](https://arxiv.org/abs/2504.04823) found W8A8 and W4A16 quantization can be close to lossless, but lower bit-widths carry real accuracy risk, and RL-trained reasoning models degrade more than others.
- Long chains of thought give quantization error more steps to accumulate.
- So a model that reasons in fewer tokens should be faster on-device and might be more robust to quantization. This project tests that.

## Pipeline

```mermaid
flowchart LR
    A[Qwen3 base<br/>thinking off] --> B[GRPO Run A<br/>correctness + format]
    B --> C[GRPO Run B<br/>+ length reward]
    C --> D[Merge LoRA<br/>FP16]
    D --> E[GGUF via llama.cpp<br/>Q8_0, Q4_K_M, ...]
    D --> F[MLC q4f16_1]
    E --> G[Laptop CPU<br/>llama.cpp]
    F --> H[Browser<br/>WebLLM / WebGPU]
    X[One eval harness, one prompt] -.-> A & B & C & E & G
```

Run B is the model you ship. The same eval harness and prompt are used at every stage, so every number is comparable.

## Scope

### Milestone 1: sprint (Wed Dec 16 to Sat Dec 19, 2026)

- Model: **Qwen3-0.6B**, non-thinking mode.
- Data: GSM8K only (train minus a 500-problem validation split; test for reporting).
- Training: GRPO Run A (correctness + format), short Run B (+ length reward).
- Export: merged FP16, GGUF Q8_0 and Q4_K_M, MLC q4f16_1.
- Deploy: WebLLM browser demo on Vercel or GitHub Pages.
- Measure: accuracy and tokens (FP16, Q8_0, Q4_K_M), laptop llama.cpp speed, browser speed on the laptop.
- README with results tables.

### Milestone 2: full project (after the sprint)

- Qwen3-1.7B runs.
- Ablations: `dr_grpo` vs `dapo` loss, LoRA rank 1 vs 32, format reward on/off, length budgets 128/256/512.
- MATH-500 (needs a LaTeX-aware grader, see `05-eval-harness-spec.md`).
- Perturbed GSM8K problems or GSM-Symbolic for robustness.
- Q6_K, Q3_K_M, Q2_K GGUF builds; accuracy-vs-bit-width chart.
- Phone numbers collected from friends through the browser demo.
- Model card, blog post.

### Out of scope

- A native Android or iOS app.
- Thinking mode (Qwen3-0.6B in thinking mode doesn't finish its reasoning within a usable token budget; see `03-prompt-and-data-spec.md`).
- Qwen3.5 (stretch goal only; its hybrid architecture adds export risk).

## Deliverables

1. Training repo: reward functions with tests, GRPO notebooks, one eval harness.
2. Hugging Face repos: merged weights, GGUF files, MLC build.
3. Live browser demo URL.
4. Results tables in `docs/11-results.md` and the README.
5. (Milestone 2) Write-up and model card.

## Success measures

| Measure | Measured on | Why it matters |
| --- | --- | --- |
| Accuracy | GSM8K test (1,319 problems; sprint may use the fixed 500 subset) | Did RL help? |
| Mean completion tokens | Same runs | Shorter reasoning means faster answers on-device |
| Accuracy drop FP16 → Q8_0 → Q4_K_M | GGUF files served by `llama-server` | Does the RL gain survive quantization? |
| Decode tokens/s, median time to answer | llama.cpp on laptop CPU (4 threads); WebLLM in browser | The on-device experience |
| File size, peak RAM | Each build | Will it fit on a phone? |

Statistical note: on n problems at accuracy p, the standard error is sqrt(p(1 − p)/n). At p ≈ 0.7 that is about ±1.3 points on 1,319 problems and ±2 points on 500. Treat gaps smaller than about 2 standard errors as noise.

## Headline we want

"Run B answers N% faster at the same accuracy, and loses only X points at 4-bit." Either outcome on the quantization question is a valid finding; report it honestly.
