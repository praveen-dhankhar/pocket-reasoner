"""GRPO reward functions in TRL's signature (docs/04). Parsing lives in answer.py only."""

from .answer import count_answer_lines, is_correct


def _text(completion) -> str:
    # Conversational datasets give [{"role": "assistant", "content": "..."}];
    # pre-rendered string prompts give plain strings. Accept both.
    return completion if isinstance(completion, str) else completion[0]["content"]


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """1.0 if the last ANSWER: line equals the gold number, else 0.0. The real objective."""
    return [1.0 if is_correct(_text(c), g) else 0.0 for c, g in zip(completions, answer)]


def format_reward(completions, **kwargs) -> list[float]:
    """0.2 for exactly one ANSWER: line. Small weight: it teaches the contract, then saturates."""
    return [0.2 if count_answer_lines(_text(c)) == 1 else 0.0 for c in completions]


def make_length_reward(tokenizer, budget: int = 256, alpha: float = 0.5):
    """Penalty for CORRECT answers over `budget` tokens, capped at -alpha (L1/LCPO idea).

    Wrong answers get 0.0, so short-and-wrong (max 0.2) never beats
    long-and-right (min 1.0 - alpha + 0.2 = 0.7).
    """

    def length_reward(completions, answer, **kwargs) -> list[float]:
        out = []
        for c, g in zip(completions, answer):
            text = _text(c)
            if not is_correct(text, g):
                out.append(0.0)
                continue
            # Re-tokenize instead of using TRL's completion_ids: Unsloth's patched
            # trainer may not pass them, and they include EOS. Cost is negligible.
            n = len(tokenizer(text, add_special_tokens=False).input_ids)
            out.append(-alpha * min(max(0, n - budget) / budget, 1.0))
        return out

    length_reward.__name__ = "length_reward"  # TRL logs each reward under its function name
    return length_reward
