# 04 — Rewards spec

The reward functions are the entire definition of what the model learns. Treat them like production code: small, tested, and never changed silently.

## Rewards

| Reward | Value | Used in | Purpose |
| --- | --- | --- | --- |
| `correctness_reward` | 1.0 if `is_correct(completion, gold)`, else 0.0 | Run A, Run B | The real objective |
| `format_reward` | 0.2 if the completion has exactly one `ANSWER:` match, else 0.0 | Run A, Run B | Teaches the output contract early |
| `length_reward` | Correct answers only: −α × min(1, max(0, n − budget) / budget). Wrong answers: 0.0 | Run B only | Shorter reasoning without ever making "short and wrong" beat "long and right" |

- `n` is the completion's token count from the model's tokenizer.
- Defaults: `budget=256`, `alpha=0.5`. With α = 0.5, a correct but long answer still totals at least 1.0 − 0.5 = 0.5 (0.7 with the format reward), above any wrong answer's maximum of 0.2.
- In the public Qwen3-0.6B GSM8K run, a 0.2-weight format reward saturated within about 25 steps; expect the same.
- The length reward is a simplified form of the idea in [L1 / LCPO](https://arxiv.org/abs/2503.04697) (RL with a length term in the reward).

## Reference implementation

```python
# src/pocket_reasoner/rewards.py
from .answer import is_correct, count_answer_lines

def _text(completion) -> str:
    # TRL passes chat-format completions: [{"role": "assistant", "content": "..."}]
    return completion[0]["content"]

def correctness_reward(completions, answer, **kwargs):
    return [1.0 if is_correct(_text(c), g) else 0.0 for c, g in zip(completions, answer)]

def format_reward(completions, **kwargs):
    return [0.2 if count_answer_lines(_text(c)) == 1 else 0.0 for c in completions]

def make_length_reward(tokenizer, budget: int = 256, alpha: float = 0.5):
    def length_reward(completions, answer, **kwargs):
        out = []
        for c, g in zip(completions, answer):
            text = _text(c)
            if not is_correct(text, g):
                out.append(0.0)
                continue
            n = len(tokenizer(text, add_special_tokens=False).input_ids)
            over = max(0, n - budget) / budget
            out.append(-alpha * min(over, 1.0))
        return out
    length_reward.__name__ = "length_reward"   # TRL logs rewards by function name
    return length_reward
```

Before relying on this, check the current TRL docs for the reward-function signature (it may also pass `completion_ids`, which would let you skip re-tokenizing).

## Required tests (`tests/test_rewards.py`, `tests/test_answer.py`)

### Parsing

| Input completion | Gold | `parse_answer` | `is_correct` |
| --- | --- | --- | --- |
| `"... ANSWER: 1,200"` | 1200 | 1200.0 | True |
| `"... ANSWER: $1200"` | 1200 | 1200.0 | True |
| `"ANSWER: 42.0"` | 42 | 42.0 | True |
| `"ANSWER: -3"` | -3 | -3.0 | True |
| `"ANSWER: 3\nANSWER: 4"` | 4 | 4.0 (last match) | True |
| `"The answer is 4."` | 4 | None | False |
| `""` | 4 | None | False |
| `"ANSWER: forty"` | 40 | None | False |
| `"ANSWER: 0.5"` | 0.5 | 0.5 | True |

### Rewards

- `format_reward` gives 0.2 for one `ANSWER:` line, 0.0 for zero or two.
- `correctness_reward` returns one float per completion, in order.
- `length_reward`:
  - correct, n ≤ budget → 0.0
  - correct, n = 1.5 × budget → −0.25 (with α = 0.5)
  - correct, n ≥ 2 × budget → −0.5
  - wrong, any length → 0.0
- No function raises on empty strings or missing answer lines.

### Gold extraction

- All GSM8K train and test gold answers parse to floats (one test that loops over the dataset; mark it `@pytest.mark.slow` if it needs a download).

## Reward-hacking watchlist

If training reward rises but validation accuracy stays flat, the model found a loophole. Known patterns to check for in sampled completions:

- Several `ANSWER:` lines hedging between values (format reward blocks this; correctness uses the last).
- Answer line copied from the question's numbers without work.
- Empty or near-empty reasoning that still gets lucky (watch accuracy on `val`, not reward).
- Answer printed in a different format the parser half-accepts.

When you find one: add the case to the tests first, then fix the parser or reward, then re-run the smoke test.
