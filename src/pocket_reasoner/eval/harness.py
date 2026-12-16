"""One harness for every model, checkpoint and precision (docs/05).

problems -> rendered prompts -> backend -> predictions.jsonl + summary.json
"""

import json
import math
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

from ..answer import count_answer_lines, is_correct, parse_answer
from ..prompt import render_prompt

# Of the answers that FINISHED: a template mismatch shows up as finished answers with no
# ANSWER line. Truncated answers are model behaviour, already reported as pct_truncated.
MAX_UNPARSEABLE_PCT = 20.0


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    p = sum(r["correct"] for r in rows) / n
    toks = [r["completion_tokens"] for r in rows]

    def pct(cond) -> float:
        return round(100 * sum(cond(r) for r in rows) / n, 1)

    return {
        "n": n,
        "accuracy": round(p, 4),
        "stderr": round(math.sqrt(p * (1 - p) / n), 4),
        "mean_completion_tokens": round(statistics.mean(toks), 1),
        "median_completion_tokens": statistics.median(toks),
        "pct_truncated": pct(lambda r: r["finish_reason"] == "length"),
        "pct_unparseable": pct(lambda r: r["pred"] is None),
        "pct_format_ok": pct(lambda r: r["format_ok"]),
        "median_latency_s": round(statistics.median(r["latency_s"] for r in rows), 3),
    }


def run_eval(
    backend, problems, tokenizer, out_dir, meta: dict, max_tokens: int = 768, thinking: bool = False
) -> dict:
    """meta: model_name, backend, dataset, split, subset, limit, notes."""
    prompts = [render_prompt(p["question"], tokenizer, thinking) for p in problems]
    print("=== first rendered prompt ===\n" + prompts[0] + "\n=== end prompt ===", flush=True)
    gens = backend.generate(prompts, max_tokens)

    rows = [
        {
            "id": p["id"],
            "question": p["question"],
            "gold": p["gold"],
            "completion": g.text,
            "pred": parse_answer(g.text),
            "correct": is_correct(g.text, p["gold"]),
            "format_ok": count_answer_lines(g.text) == 1,
            # Counted here, the same way for every backend, with the base tokenizer:
            # the same count the training length reward uses (docs/04).
            "completion_tokens": len(tokenizer(g.text, add_special_tokens=False).input_ids),
            "finish_reason": g.finish_reason,
            "latency_s": round(g.latency_s, 3),
        }
        for p, g in zip(problems, gens)
    ]
    notes = meta.pop("notes", "")
    summary = {
        **meta,
        **summarize(rows),
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "thinking": thinking,
        "git_commit": _git_commit(),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "notes": notes,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Files are written first so a failing run still leaves evidence to read.
    finished = [r for r in rows if r["finish_reason"] != "length"]
    bad = 100 * sum(r["pred"] is None for r in finished) / max(len(finished), 1)
    if bad > MAX_UNPARSEABLE_PCT:
        raise RuntimeError(
            f"{bad:.1f}% of finished answers unparseable (> {MAX_UNPARSEABLE_PCT}%): "
            "check the prompt and chat template before blaming the model."
        )
    return summary
