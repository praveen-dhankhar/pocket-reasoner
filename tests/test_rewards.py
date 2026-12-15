from types import SimpleNamespace

from pocket_reasoner.rewards import correctness_reward, format_reward, make_length_reward


def chat(text):
    return [{"role": "assistant", "content": text}]


def word_tokenizer(text, add_special_tokens=False):
    # One token per whitespace-separated word, so tests control n exactly.
    return SimpleNamespace(input_ids=text.split())


def correct_with_n_tokens(n):
    # "ANSWER: 4" is two words.
    return chat("w " * (n - 2) + "ANSWER: 4")


def test_format_reward():
    comps = [chat("ANSWER: 4"), chat("no answer"), chat("ANSWER: 3\nANSWER: 4")]
    assert format_reward(comps) == [0.2, 0.0, 0.0]


def test_correctness_reward_in_order():
    comps = [chat("ANSWER: 4"), chat("ANSWER: 5"), chat("ANSWER: 6")]
    assert correctness_reward(comps, answer=[4.0, 4.0, 6.0]) == [1.0, 0.0, 1.0]


def test_accepts_plain_string_completions():
    assert correctness_reward(["ANSWER: 4"], answer=[4.0]) == [1.0]
    assert format_reward(["ANSWER: 4"]) == [0.2]


def test_length_reward():
    reward = make_length_reward(word_tokenizer, budget=10, alpha=0.5)
    comps = [correct_with_n_tokens(n) for n in (5, 10, 15, 20, 40)]
    assert reward(comps, answer=[4.0] * 5) == [0.0, 0.0, -0.25, -0.5, -0.5]


def test_length_reward_ignores_wrong_answers():
    reward = make_length_reward(word_tokenizer, budget=10, alpha=0.5)
    comps = [chat("w " * 50 + "ANSWER: 5"), chat("no answer")]
    assert reward(comps, answer=[4.0, 4.0]) == [0.0, 0.0]
    assert reward.__name__ == "length_reward"


def test_long_right_beats_short_wrong():
    reward = make_length_reward(word_tokenizer, budget=10, alpha=0.5)
    long_right, short_wrong = correct_with_n_tokens(100), chat("ANSWER: 5")
    comps, gold = [long_right, short_wrong], [4.0, 4.0]
    totals = [
        sum(r)
        for r in zip(correctness_reward(comps, gold), format_reward(comps), reward(comps, gold))
    ]
    assert totals[0] == 0.7 and totals[1] == 0.2


def test_no_reward_raises_on_empty():
    reward = make_length_reward(word_tokenizer)
    comps, gold = [chat("")], [4.0]
    assert correctness_reward(comps, gold) == [0.0]
    assert format_reward(comps) == [0.0]
    assert reward(comps, gold) == [0.0]
