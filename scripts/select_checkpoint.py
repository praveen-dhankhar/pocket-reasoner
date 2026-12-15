"""Pick a run's best checkpoint on the VALIDATION split (docs/06). Never looks at test.

Reads <run_dir>/checkpoints/*/summary.json (from the eval_checkpoints kernel),
writes <run_dir>/best_checkpoint.txt and copies the winner's summary.json to
<run_dir>/summary.json.

Usage: python scripts/select_checkpoint.py results/runs/pr-0.6b-runA
"""

import json
import shutil
import sys
from pathlib import Path


def pick_best(summaries: dict[str, dict]) -> str:
    """Highest val accuracy; ties go to fewer mean tokens (shorter is the goal)."""
    for name, s in summaries.items():
        if s["subset"] not in ("val", "val200"):
            raise ValueError(f"{name} was scored on {s['subset']!r}; select on val only")
    return max(summaries, key=lambda n: (summaries[n]["accuracy"], -summaries[n]["mean_completion_tokens"]))


def main() -> None:
    run_dir = Path(sys.argv[1])
    paths = sorted(run_dir.glob("checkpoints/*/summary.json"))
    if not paths:
        sys.exit(f"no checkpoints/*/summary.json under {run_dir}")
    summaries = {p.parent.name: json.loads(p.read_text()) for p in paths}
    best = pick_best(summaries)
    s = summaries[best]
    (run_dir / "best_checkpoint.txt").write_text(
        f"{best}\nval accuracy {s['accuracy']} (n={s['n']}), mean tokens {s['mean_completion_tokens']}\n"
    )
    shutil.copy(run_dir / "checkpoints" / best / "summary.json", run_dir / "summary.json")
    print(f"best: {best}  accuracy={s['accuracy']}  mean_tokens={s['mean_completion_tokens']}")


if __name__ == "__main__":
    main()
