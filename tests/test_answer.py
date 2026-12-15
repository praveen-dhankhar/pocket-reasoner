import pytest

from pocket_reasoner.answer import count_answer_lines, extract_gold, is_correct, parse_answer

# The parsing table from docs/04-rewards-spec.md.
CASES = [
    ("... ANSWER: 1,200", 1200, 1200.0, True),
    ("... ANSWER: $1200", 1200, 1200.0, True),
    ("ANSWER: 42.0", 42, 42.0, True),
    ("ANSWER: -3", -3, -3.0, True),
    ("ANSWER: 3\nANSWER: 4", 4, 4.0, True),  # last match wins
    ("The answer is 4.", 4, None, False),
    ("", 4, None, False),
    ("ANSWER: forty", 40, None, False),
    ("ANSWER: 0.5", 0.5, 0.5, True),
]


@pytest.mark.parametrize("completion,gold,parsed,correct", CASES)
def test_parse_and_correct(completion, gold, parsed, correct):
    assert parse_answer(completion) == parsed
    assert is_correct(completion, gold) is correct


def test_sentence_period_after_number():
    assert parse_answer("So 3 x 400 = 1200.\nANSWER: 1,200.") == 1200.0


def test_count_answer_lines():
    assert count_answer_lines("ANSWER: 4") == 1
    assert count_answer_lines("no answer") == 0
    assert count_answer_lines("ANSWER: 3\nANSWER: 4") == 2


def test_extract_gold():
    assert extract_gold("She pays 3 * 400 = <<3*400=1200>>1200.\n#### 1,200") == 1200.0
    assert extract_gold("#### -5") == -5.0


@pytest.mark.slow
def test_every_gsm8k_gold_parses():
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    assert (len(ds["train"]), len(ds["test"])) == (7473, 1319)
    for split in ("train", "test"):
        for row in ds[split]:
            assert isinstance(extract_gold(row["answer"]), float)
