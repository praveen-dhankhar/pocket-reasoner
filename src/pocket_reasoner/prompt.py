"""The one prompt. Training, eval, export checks and the web demo all use this text.

docs/03-prompt-and-data-spec.md is the contract; web/src/prompt.ts mirrors it
and tests/test_prompt.py checks the two match.
"""

SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step, keeping the "
    "reasoning short. Finish with exactly one final line in this form:\n"
    "ANSWER: <number>"
)


def build_messages(question: str) -> list[dict]:
    # Zero-shot, no few-shot examples: short prompts, identical across backends.
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]


def render_prompt(question: str, tokenizer, thinking: bool = False) -> str:
    """Render with the Qwen3 chat template, ready for a plain completions endpoint.

    thinking=True exists only for the one baseline that documents why it is off.
    """
    return tokenizer.apply_chat_template(
        build_messages(question),
        tokenize=False,
        add_generation_prompt=True,
        # Thinking off: Qwen3-0.6B in thinking mode never closed <think> within
        # 2,560 tokens in a public GRPO run (0% GSM8K). See docs/03.
        enable_thinking=thinking,
    )
