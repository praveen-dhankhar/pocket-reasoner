"""Val accuracy split by solution length (docs/06, Run B step 4): did the hardest third suffer?

Steps = lines in the GSM8K gold solution before '####', a proxy for reasoning steps.
Problems are ranked by steps and cut into equal thirds; runs are compared side by side.
Only for val predictions (val ids index the GSM8K train split).

  python scripts/step_split.py results/runs/pr-0.6b-runA/checkpoints/checkpoint-150/predictions.jsonl \
      results/runs/pr-0.6b-runB/checkpoints/checkpoint-90/predictions.jsonl
"""

import json
import sys


def steps(solution: str) -> int:
    return solution.split("####")[0].strip().count("\n") + 1


def thirds(step_by_id: dict[int, int]) -> dict[int, int]:
    """0 = fewest steps, 2 = most. Ranked (ties by id) so the thirds are equal-sized."""
    order = sorted(step_by_id, key=lambda i: (step_by_id[i], i))
    return {i: 3 * rank // len(order) for rank, i in enumerate(order)}


def main() -> None:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    runs = {p: [json.loads(line) for line in open(p)] for p in sys.argv[1:]}
    ids = {r["id"] for rows in runs.values() for r in rows}
    third = thirds({i: steps(ds[i]["answer"]) for i in ids})
    print("| predictions | short third | middle third | long third |\n| --- | --- | --- | --- |")
    for path, rows in runs.items():
        cells = []
        for t in range(3):
            group = [r["correct"] for r in rows if third[r["id"]] == t]
            cells.append(f"{100 * sum(group) / len(group):.1f} (n={len(group)})")
        print(f"| {path} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
