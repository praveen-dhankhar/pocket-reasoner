"""GSM8K loading with the fixed split ID files. Never re-splits at runtime (docs/03)."""

import json
from pathlib import Path

from .answer import extract_gold

# Resolved from the repo checkout: Kaggle notebooks clone the repo and install
# it editable, because training/ and configs live outside the package anyway.
SPLITS_DIR = Path(__file__).resolve().parents[2] / "data" / "splits"

# subset -> (GSM8K split its IDs index into, ID file name)
SUBSETS = {
    "val": ("train", "val"),
    "val200": ("train", "val"),
    "test500": ("test", "test500"),
    "test200": ("test", "test200"),
}


def load_ids(name: str) -> list[int]:
    return json.loads((SPLITS_DIR / f"gsm8k_{name}_ids.json").read_text())


def problem_ids(split: str, subset: str, n_rows: int) -> list[int]:
    """Row indices for a subset. subset='all' on train means train MINUS val."""
    if subset == "all":
        held_out = set(load_ids("val")) if split == "train" else set()
        return [i for i in range(n_rows) if i not in held_out]
    src_split, file_name = SUBSETS[subset]
    if split != src_split:
        raise ValueError(f"subset {subset!r} indexes GSM8K {src_split!r}, not {split!r}")
    ids = load_ids(file_name)
    return ids[:200] if subset == "val200" else ids


def load_problems(split: str, subset: str = "all") -> list[dict]:
    """[{'id', 'question', 'gold'}] for GSM8K `split` ('train' or 'test') restricted to `subset`."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [
        {"id": i, "question": ds[i]["question"], "gold": extract_gold(ds[i]["answer"])}
        for i in problem_ids(split, subset, len(ds))
    ]


def load_grpo_train(tokenizer):
    """GSM8K train MINUS val as TRL rows: {"prompt": rendered string, "answer": gold}.

    Prompts are pre-rendered with prompt.render_prompt() (thinking off) instead of
    passing chat messages, so training sees byte-identical prompts to the eval
    harness whatever TRL/Unsloth version does with chat templates. TRL treats
    string prompts as "standard" format and hands rewards plain-string completions.
    """
    from datasets import Dataset

    from .prompt import render_prompt

    return Dataset.from_list(
        [
            {"prompt": render_prompt(p["question"], tokenizer), "answer": p["gold"]}
            for p in load_problems("train", "all")
        ]
    )
