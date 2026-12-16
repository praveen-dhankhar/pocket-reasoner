# 02 — Architecture

## Repository layout

```
pocket-reasoner/
├── CLAUDE.md
├── README.md                      # results-first project README
├── pyproject.toml                 # package + [dev] extras
├── .env.example                   # HF_TOKEN=, HF_USER=, WANDB_API_KEY=
├── docs/                          # these specs
├── src/pocket_reasoner/
│   ├── __init__.py
│   ├── prompt.py                  # THE prompt template + build_messages() + render_prompt()
│   ├── answer.py                  # extract_gold(), parse_answer(), is_correct()
│   ├── data.py                    # load GSM8K, apply fixed splits, to GRPO dataset format
│   ├── rewards.py                 # correctness_reward, format_reward, make_length_reward
│   └── eval/
│       ├── __init__.py
│       ├── backends.py            # OpenAIBackend (HTTP /v1/completions), HFBackend (in-process)
│       └── harness.py             # run_eval(): problems -> predictions.jsonl + summary.json; accuracy, stderr, token stats
├── scripts/
│   ├── make_splits.py             # writes data/splits/*.json (run once, commit)
│   ├── run_eval.py                # CLI wrapper around eval.harness
│   ├── summarize_results.py       # results/**/summary.json -> docs/11-results.md tables
│   ├── merge_lora.py              # adapter + base -> merged FP16; checks 50 val answers; pushes
│   ├── select_checkpoint.py       # best checkpoint on val -> best_checkpoint.txt
│   ├── step_split.py              # val accuracy by solution-length thirds (Run B check)
│   ├── export_gguf.sh             # convert + quantize
│   ├── export_mlc.sh              # convert_weight + gen_config
│   └── bench_native.sh            # llama-bench + llama-server timing on the laptop
├── training/
│   ├── grpo_train.py              # the training entry point, used by notebooks
│   ├── configs/
│   │   ├── smoke.yaml
│   │   ├── run_a.yaml
│   │   └── run_b.yaml
│   └── kaggle/
│       ├── VERSIONS.md            # pinned package versions that worked
│       ├── install_train.sh       # Unsloth T4 install for the training kernels
│       ├── kaggle_io.py           # find checkpoints from kernel_sources; rebuild merged Run A
│       ├── env_check/             # each folder: kernel-metadata.json + script
│       ├── baseline/
│       ├── smoke/
│       ├── run_a/
│       ├── run_b/
│       ├── eval_checkpoints/
│       ├── merge/
│       ├── final_eval/     # T15 FP16 test500/test200 (skips committed results)
│       └── mlc/            # MLC q4f16_1 conversion (CPU kernel; macOS wheels broken)
├── tests/
│   ├── test_answer.py
│   ├── test_rewards.py
│   ├── test_prompt.py             # includes: web/src/prompt.ts matches prompt.py
│   └── test_splits.py
├── data/
│   └── splits/
│       ├── gsm8k_val_ids.json     # 500 train indices held out for validation
│       ├── gsm8k_test500_ids.json # fixed 500-problem test subset
│       └── gsm8k_test200_ids.json # fixed 200-problem test subset (quant + native evals)
├── results/
│   ├── baselines/  runs/  quant/  native/  web/
└── web/
    ├── index.html
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── main.ts
        ├── worker.ts
        ├── prompt.ts              # mirror of prompt.py (tested for equality)
        ├── stats.ts
        └── samples.ts             # 5 sample GSM8K questions
```

## Module responsibilities

| Module | Owns | Must not |
| --- | --- | --- |
| `prompt.py` | System prompt text, message building, rendering with the Qwen3 chat template (thinking off) | Be duplicated anywhere in Python |
| `answer.py` | Gold extraction from GSM8K, parsing the model's `ANSWER:` line, numeric comparison | Know about rewards or training |
| `data.py` | Loading datasets, applying split ID files, producing `{"prompt": messages, "answer": gold}` rows | Randomly re-split at runtime (splits come from JSON files) |
| `rewards.py` | Reward functions in TRL's signature | Re-implement parsing (import `answer.py`) |
| `eval/backends.py` | Turning a rendered prompt into a completion + token count + finish reason | Apply the chat template differently per backend |
| `eval/harness.py` | Running a dataset subset, writing outputs | Contain backend-specific code |
| `training/grpo_train.py` | Loading model + LoRA, building `GRPOConfig` from YAML, training, pushing checkpoints | Hard-code hyperparameters (they live in YAML) |

## Data flow

1. `make_splits.py` → fixed ID files in `data/splits/` (committed).
2. `data.py` + `prompt.py` → GRPO training rows (chat messages + gold answer).
3. Kaggle notebook installs this package from GitHub, runs `grpo_train.py --config run_a.yaml`, and pushes checkpoints to the Hugging Face Hub.
4. `eval_checkpoints` notebook scores each checkpoint on the validation split. The best one is recorded in `results/runs/<run>/best_checkpoint.txt`.
5. `merge_lora.py` → merged FP16 → `export_gguf.sh` and `export_mlc.sh`.
6. `run_eval.py` with `--backend openai` scores GGUF files served by `llama-server`.
7. `bench_native.sh` and the web demo produce speed numbers in `results/native/` and `results/web/`.
8. `summarize_results.py` rebuilds tables in `docs/11-results.md`.

## Key interfaces

### Prompt

```python
# src/pocket_reasoner/prompt.py
SYSTEM_PROMPT: str                          # exact text in 03-prompt-and-data-spec.md
def build_messages(question: str) -> list[dict]   # [{"role":"system",...},{"role":"user",...}]
def render_prompt(question: str, tokenizer) -> str  # apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)
```

### Answer

```python
# src/pocket_reasoner/answer.py
def extract_gold(gsm8k_answer_field: str) -> float
def parse_answer(completion: str) -> float | None
def count_answer_lines(completion: str) -> int
def is_correct(completion: str, gold: float) -> bool
```

### Rewards (TRL signature)

```python
def correctness_reward(completions, answer, **kwargs) -> list[float]
def format_reward(completions, **kwargs) -> list[float]
def make_length_reward(tokenizer, budget: int = 256, alpha: float = 0.5)  # returns a reward fn
```

`completions` arrive in chat format: a list where each item is `[{"role": "assistant", "content": "..."}]`. The dataset column `answer` is passed by keyword.

### Eval backend

```python
class Backend(Protocol):
    def generate(self, prompts: list[str], max_tokens: int) -> list[Generation]: ...

@dataclass
class Generation:
    text: str
    finish_reason: str        # "stop" or "length"
    latency_s: float
```

The harness, not the backend, counts `completion_tokens` (see `05-eval-harness-spec.md`).

## Naming

| Thing | Pattern | Example |
| --- | --- | --- |
| Model name | `pr-<size>-<run>[-<quant>]` | `pr-0.6b-runB-Q4_K_M` |
| HF merged repo | `<hf-user>/pocket-reasoner-<size>-<run>` | `<hf-user>/pocket-reasoner-0.6b-runB` |
| HF GGUF repo | `...-<run>-GGUF` | `<hf-user>/pocket-reasoner-0.6b-runB-GGUF` |
| HF MLC repo | `...-<run>-q4f16_1-MLC` | `<hf-user>/pocket-reasoner-0.6b-runB-q4f16_1-MLC` |
| GGUF file | `pr-<size>-<run>-<quant>.gguf` | `pr-0.6b-runB-Q4_K_M.gguf` |
| Result folder | `results/<kind>/<model-name>/` | `results/quant/pr-0.6b-runB-Q4_K_M/` |
| Kaggle kernel slug | `pocket-reasoner-<task>` | `pocket-reasoner-run-a` |

`<hf-user>` comes from `HF_USER` in `.env`.
