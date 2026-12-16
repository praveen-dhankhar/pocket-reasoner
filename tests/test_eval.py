import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pocket_reasoner.eval.backends import Generation
from pocket_reasoner.eval.harness import run_eval

ROOT = Path(__file__).parents[1]


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=text.split())


class FakeBackend:
    def __init__(self, texts, finish="stop"):
        self.texts, self.finish = texts, finish

    def generate(self, prompts, max_tokens):
        return [Generation(t, self.finish, 1.0) for t in self.texts]


META = {"model_name": "fake", "backend": "fake", "dataset": "gsm8k",
        "split": "test", "subset": "all", "limit": None, "notes": ""}
PROBLEMS = [{"id": i, "question": f"q{i}", "gold": 4.0} for i in range(5)]


def test_run_eval_writes_files(tmp_path):
    # 1 of 5 unparseable = 20.0%: exactly at the guard, which must not trip.
    texts = ["2 + 2 = 4\nANSWER: 4", "ANSWER: 5", "ANSWER: 3\nANSWER: 4", "four", "ANSWER: 4"]
    s = run_eval(FakeBackend(texts), PROBLEMS, FakeTokenizer(), tmp_path, dict(META))
    rows = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert [r["correct"] for r in rows] == [True, False, True, False, True]
    assert rows[0]["completion_tokens"] == 7
    assert (s["n"], s["accuracy"], s["pct_unparseable"], s["pct_format_ok"]) == (5, 0.6, 20.0, 60.0)
    assert s["stderr"] == 0.2191  # sqrt(0.6 * 0.4 / 5)
    assert json.loads((tmp_path / "summary.json").read_text()) == s


def test_run_eval_fails_loudly_on_unparseable(tmp_path):
    with pytest.raises(RuntimeError, match="unparseable"):
        run_eval(FakeBackend(["no"] * 5), PROBLEMS, FakeTokenizer(), tmp_path, dict(META))
    assert (tmp_path / "summary.json").exists()  # evidence kept


def test_truncated_answers_do_not_trip_the_guard(tmp_path):
    # Cut off at max_tokens = long reasoning, not a template bug: reported, not raised.
    s = run_eval(FakeBackend(["still thinking"] * 5, finish="length"), PROBLEMS, FakeTokenizer(),
                 tmp_path, dict(META))
    assert (s["pct_truncated"], s["pct_unparseable"]) == (100.0, 100.0)


def test_summarize_replaces_only_marked_block():
    spec = importlib.util.spec_from_file_location("summ", ROOT / "scripts" / "summarize_results.py")
    summ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summ)
    doc = "intro\n<!-- BEGIN:accuracy -->\nold\n<!-- END:accuracy -->\noutro\n"
    new = summ.replace_block(doc, "accuracy", "NEW")
    assert new == "intro\n<!-- BEGIN:accuracy -->\nNEW\n<!-- END:accuracy -->\noutro\n"
    with pytest.raises(ValueError):
        summ.replace_block(doc, "quant", "x")


def test_pick_best_checkpoint():
    spec = importlib.util.spec_from_file_location("sel", ROOT / "scripts" / "select_checkpoint.py")
    sel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sel)

    def s(acc, toks, subset="val"):
        return {"accuracy": acc, "mean_completion_tokens": toks, "subset": subset}

    # Tie on accuracy goes to the shorter checkpoint.
    assert sel.pick_best({"c50": s(0.6, 200), "c100": s(0.7, 250), "c150": s(0.7, 180)}) == "c150"
    with pytest.raises(ValueError, match="val only"):
        sel.pick_best({"c50": s(0.6, 200, subset="test500")})


def test_step_split_thirds():
    spec = importlib.util.spec_from_file_location("ss", ROOT / "scripts" / "step_split.py")
    ss = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ss)
    assert ss.steps("a\nb\nc\n#### 5") == 3
    assert ss.steps("one line #### 2") == 1
    t = ss.thirds({10: 5, 11: 1, 12: 3, 13: 1, 14: 9, 15: 2})
    assert sorted(t.values()) == [0, 0, 1, 1, 2, 2]  # equal-sized thirds
    assert t[11] == t[13] == 0 and t[14] == 2  # fewest steps first, most steps last
