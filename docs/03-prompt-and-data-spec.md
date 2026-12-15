# 03 — Prompt and data spec

This is the contract every other part depends on. Change it only with the owner's approval, and if you do, re-run every baseline.

## Model mode: thinking off

Use Qwen3 in **non-thinking mode** everywhere: training, eval, export checks and the browser.

Why: in a [public GRPO run on Qwen3-0.6B](https://huggingface.co/cmpatino/qwen-grpo-r5), thinking mode never closed its `<think>` block within 2,560 tokens and scored 0% on GSM8K. The author forced an empty think block and asked for step-by-step work ending in an answer line. Short visible reasoning is also what we want on-device.

How: render prompts with the tokenizer's chat template and `enable_thinking=False`:

```python
tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
```

The rendered string is what every backend receives. Backends that apply their own chat template (WebLLM) must be checked to produce the same thing (see `08-web-demo-spec.md`).

## Prompt text

```python
SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step, keeping the "
    "reasoning short. Finish with exactly one final line in this form:\n"
    "ANSWER: <number>"
)
```

Messages:

```python
[
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": question.strip()},
]
```

- No few-shot examples. Zero-shot keeps prompts short and identical across backends.
- The same text is mirrored in `web/src/prompt.ts`; `tests/test_prompt.py` reads the TS file and asserts the strings match.

## Answer format

- The model must end with one line `ANSWER: <number>`.
- `<number>` may include a leading `$`, a minus sign, thousands separators and a decimal part: `ANSWER: $1,200`, `ANSWER: -3`, `ANSWER: 42.0`.
- Parsing takes the **last** `ANSWER:` match. The format reward separately requires exactly one.

Regex (in `answer.py`):

```python
ANSWER_RE = re.compile(r"ANSWER:\s*\$?\s*(-?[\d,]*\.?\d+)")
```

Comparison: parse both sides to float after removing commas; correct if `abs(pred - gold) < 1e-6`.

## Gold answers (GSM8K)

The GSM8K `answer` field ends with `#### <number>`. Take the text after the last `####`, strip whitespace, remove commas, parse to float. Example: `"... #### 1,200"` → `1200.0`.

Write a test that every one of the 7,473 + 1,319 gold answers parses without error.

## Datasets and splits

| Split name | Source | Size | Use |
| --- | --- | --- | --- |
| `train` | GSM8K train minus `val` | 6,973 | GRPO training |
| `val` | GSM8K train, IDs in `gsm8k_val_ids.json` | 500 | Checkpoint selection, all tuning |
| `val200` | First 200 IDs of `val` | 200 | Quick checks during training |
| `test` | GSM8K test | 1,319 | Final reporting only |
| `test500` | Fixed IDs in `gsm8k_test500_ids.json` | 500 | Sprint reporting (faster) |
| `test200` | Fixed IDs in `gsm8k_test200_ids.json` | 200 | Quantized and native evals on the laptop CPU |

Rules:

- `scripts/make_splits.py` creates the ID files with `random.Random(42)` over indices, writes them as sorted JSON lists, and is run **once**. Commit the files.
- `test200` is a subset of `test500`.
- IDs are dataset row indices in the Hugging Face `openai/gsm8k` `main` config.
- Nothing is ever selected or tuned on `test`, `test500` or `test200`.

## Training rows

`data.py` turns each training problem into:

```python
{"prompt": build_messages(question), "answer": extract_gold(answer_field)}
```

TRL's GRPOTrainer applies the chat template to `prompt`. Confirm in the current TRL docs how to pass `enable_thinking=False` through the trainer (e.g. a chat-template kwargs option), or pre-render prompts to strings if that is not supported. Whichever you choose, add a test or a printed sample in the smoke run that shows the rendered training prompt contains an empty think block and no thinking instructions.

## Generation settings

| Setting | Eval | Training rollouts |
| --- | --- | --- |
| Temperature | 0 (greedy) | 1.0 |
| Max new tokens | 768 | 768 (`max_completion_length`) |
| Stop | EOS / `<|im_end|>` | EOS |

## Milestone 2: MATH-500

MATH-500 answers are LaTeX expressions, not plain numbers, so the numeric parser does not apply. For MATH-500 only:

- Use a second prompt variant asking for the final answer in `\boxed{...}`.
- Grade with Hugging Face's `math-verify` library (`parse` + `verify`).
- Keep this in a separate module (`answer_math.py`) so the GSM8K path stays simple.
