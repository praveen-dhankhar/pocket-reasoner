"""Write the fixed GSM8K split ID files. Run ONCE and commit the output (docs/03).

Refuses to overwrite: re-splitting would silently change every number already
reported against these IDs.
"""

import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).resolve().parents[1] / "data" / "splits"


def main() -> None:
    names = ["val", "test500", "test200"]
    paths = {n: OUT / f"gsm8k_{n}_ids.json" for n in names}
    if any(p.exists() for p in paths.values()):
        sys.exit(f"Split files already exist in {OUT}; delete them by hand to re-split.")

    ds = load_dataset("openai/gsm8k", "main")
    rng = random.Random(42)  # fixed seed: same splits for everyone, forever
    val = sorted(rng.sample(range(len(ds["train"])), 500))
    test500 = sorted(rng.sample(range(len(ds["test"])), 500))
    test200 = sorted(rng.sample(test500, 200))  # subset of test500 by construction

    OUT.mkdir(parents=True, exist_ok=True)
    for name, ids in zip(names, [val, test500, test200]):
        paths[name].write_text(json.dumps(ids) + "\n")
        print(f"{paths[name].name}: {len(ids)} ids")


if __name__ == "__main__":
    main()
