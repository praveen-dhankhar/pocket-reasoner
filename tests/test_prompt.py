import json
from pathlib import Path

import pytest

from pocket_reasoner.prompt import SYSTEM_PROMPT, build_messages, render_prompt

WEB_PROMPT = Path(__file__).parents[1] / "web" / "src" / "prompt.ts"


def test_build_messages():
    msgs = build_messages("  What is 2 + 2?\n")
    assert msgs == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "What is 2 + 2?"},
    ]


def test_system_prompt_asks_for_answer_line():
    assert SYSTEM_PROMPT.endswith("\nANSWER: <number>")


@pytest.mark.slow
def test_rendered_prompt_has_thinking_off():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    text = render_prompt("What is 2 + 2?", tok)
    assert SYSTEM_PROMPT in text
    # enable_thinking=False makes the template pre-fill an empty think block.
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # Thinking is off via the template flag, not a "/no_think" soft switch in text.
    assert text.count("<think>") == 1 and "/no_think" not in text
    # thinking=True leaves the think block for the model to open.
    assert "<think>" not in render_prompt("What is 2 + 2?", tok, thinking=True)


@pytest.mark.skipif(not WEB_PROMPT.exists(), reason="web demo not scaffolded yet (T11)")
def test_web_prompt_matches():
    # prompt.ts must hold the prompt as a double-quoted JS string; JSON escaping
    # of this text is identical to JS escaping, so a substring check is exact.
    assert json.dumps(SYSTEM_PROMPT) in WEB_PROMPT.read_text()
