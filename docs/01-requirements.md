# 01 — Requirements

Everything needed to build Pocket Reasoner. All of it is free except an optional GPU rental for a final long run.

## Hardware

| Item | Needed for | Notes |
| --- | --- | --- |
| Free GPU: Kaggle (preferred) or Colab | Training, large evals | Kaggle: about 30 GPU-hours/week, one P100 or two T4s (16 GB each), sessions up to about 12 hours. Colab free: one T4, weekly allowance varies. T4 has **no bf16**: train in fp16. |
| Laptop | Code, tests, llama.cpp build and benchmarks, MLC conversion, web demo | No NVIDIA GPU assumed. Keep about 20 GB disk free. |
| Browser with WebGPU | Testing the demo | Chrome or Edge on desktop. Safari on iOS 26+ for iPhones; some older iPhones may not support WebGPU. |
| Phones (optional) | Real phone numbers | Friends open the demo link and paste back their stats. A borrowed Android phone with Termux is optional. |
| Optional rented GPU (L4/A10/A100) | Final long run if free GPUs are too slow | A few dollars. Ask the owner before spending. |

## Accounts

| Account | Needed for | Setup |
| --- | --- | --- |
| Hugging Face | Checkpoints, model repos, serving weights to the browser | Create a **write** token. |
| Kaggle | Free GPUs, running notebooks via CLI | Phone-verify the account so GPU and internet are allowed. Create an API token (`kaggle.json`). No Kaggle Secrets needed: kernels pass checkpoints to each other via `kernel_sources` (docs/06). |
| GitHub | Code hosting; Kaggle notebooks install the package from the repo | Repo can be private; then Kaggle needs a GitHub token secret. |
| Vercel or GitHub Pages | Hosting the web demo | Static hosting only. |
| Weights & Biases (optional) | Training curves | Trackio is a free local alternative. |

## Software, by environment

Keep three separate environments. Mixing training and export dependencies is the most common way to lose a day.

### 1. Local Python env (laptop): `.venv`

- Python 3.10+.
- `datasets`, `transformers` (tokenizer + chat template only), `httpx` or `openai` (eval client), `numpy`, `pandas`, `pytest`, `python-dotenv`, `huggingface_hub`, `kaggle`.
- Installed via `pip install -e ".[dev]"` from `pyproject.toml`.

### 2. Kaggle training env (inside notebooks)

- Kaggle's base image plus `pip install unsloth` (which brings TRL, PEFT, transformers).
- vLLM for fast rollouts if it installs cleanly on the T4; otherwise set `fast_inference=False`.
- Pin the exact versions in the notebook's first cell **once a working combination is found**, and record them in `training/kaggle/VERSIONS.md`.

### 3. Export env (laptop): separate venv, e.g. `.venv-export`

- llama.cpp: clone `https://github.com/ggml-org/llama.cpp`, build with CMake (`cmake -B build && cmake --build build --config Release -j`), and `pip install -r llama.cpp/requirements.txt` for `convert_hf_to_gguf.py`.
- MLC LLM: install the `mlc_llm` Python package following https://llm.mlc.ai/docs/install/mlc_llm.html. A CPU build is enough for `convert_weight` and `gen_config`. Compiling a WebGPU library yourself needs Emscripten; avoid it by reusing WebLLM's prebuilt Qwen3 library (see `07-export-spec.md`).

### 4. Web (laptop)

- Node.js LTS, npm.
- Vite + TypeScript, `@mlc-ai/web-llm`.
- Vercel CLI (optional).

## Data

| Dataset | ID | Use |
| --- | --- | --- |
| GSM8K | `openai/gsm8k`, config `main` | Train (7,473 problems, minus 500 for validation), test (1,319) |
| MATH-500 | `HuggingFaceH4/MATH-500` | Milestone 2 harder eval (needs LaTeX-aware grading) |
| Perturbed GSM8K | built by `scripts/make_perturbed.py` (Milestone 2) | Robustness: same problems with different numbers |
| GSM-Symbolic | see paper, arXiv 2410.05229 | Milestone 2 alternative to the perturbed set |

## Secrets

- Local: `.env` with `HF_TOKEN=...`, `WANDB_API_KEY=...` (optional), `HF_USER=...`. `.env` is in `.gitignore`.
- Kaggle: none. `get_secret` returned HTTP 400 in every CLI-pushed kernel (Dec 16), so the pipeline doesn't use Kaggle Secrets. Hub uploads run from the laptop with your local `.env`.
- Never print tokens in logs or notebooks.

## Skills the owner should brush up on

- Python and basic PyTorch.
- GRPO concepts (Phase 0 reading: `13-reading-list.md`).
- Basic TypeScript, command line, CMake.
