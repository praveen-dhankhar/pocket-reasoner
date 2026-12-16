"""Rebuild the tables in docs/11-results.md from results/**/summary.json.

Only text between <!-- BEGIN:name --> and <!-- END:name --> changes. Tables
whose results don't exist yet (quant, ondevice) are added here by the
task that first produces them.
"""

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "11-results.md"


def replace_block(doc: str, name: str, table: str) -> str:
    pattern = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
    if not pattern.search(doc):
        raise ValueError(f"markers for {name!r} not found")
    return pattern.sub(lambda m: m.group(1) + table + "\n" + m.group(2), doc)


def load_summaries(*kinds: str) -> list[dict]:
    out = []
    for kind in kinds:
        for path in sorted((ROOT / "results" / kind).glob("*/summary.json")):
            s = json.loads(path.read_text())
            if s.get("limit") is None:  # --limit runs are debug runs, never reported
                out.append(s)
    return out


def accuracy_table(summaries: list[dict]) -> str:
    lines = [
        "| Model | Subset | n | Accuracy | ± SE | Mean tokens | % truncated | % unparseable |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['model_name']} | {s['subset']} | {s['n']} | {100 * s['accuracy']:.1f} "
            f"| {100 * s['stderr']:.1f} | {s['mean_completion_tokens']:.0f} "
            f"| {s['pct_truncated']} | {s['pct_unparseable']} |"
        )
    return "\n".join(lines)


def validation_table() -> str:
    lines = [
        "| Run | Checkpoint step | val accuracy | Mean tokens | Chosen |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run_dir in sorted((ROOT / "results" / "runs").glob("*")):
        best_file = run_dir / "best_checkpoint.txt"
        best = best_file.read_text().split("\n")[0] if best_file.exists() else None
        ckpts = run_dir.glob("checkpoints/checkpoint-*/summary.json")
        for path in sorted(ckpts, key=lambda p: int(p.parent.name.split("-")[1])):
            s = json.loads(path.read_text())
            lines.append(
                f"| {run_dir.name} | {path.parent.name.split('-')[1]} | {100 * s['accuracy']:.1f} "
                f"| {s['mean_completion_tokens']:.0f} | {'yes' if path.parent.name == best else ''} |"
            )
    return "\n".join(lines)


CONFIGS = {"pr-0.6b-runA": "run_a", "pr-0.6b-runB": "run_b"}  # result folder -> training config


def training_table() -> str:
    """One row per run from its saved trainer_state.json plus the YAML it was trained with."""
    import yaml

    lines = [
        "| Run | Base | Steps | LR | Rewards | GPU | Wall time | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for path in sorted((ROOT / "results" / "runs").glob("*/trainer_state.json")):
        run = path.parent.name
        cfg = yaml.safe_load((ROOT / "training" / "configs" / f"{CONFIGS[run]}.yaml").read_text())
        log = [r for r in json.loads(path.read_text())["log_history"] if "step_time" in r]
        last = log[-25:]

        def mean(key: str) -> float:
            return sum(float(r[key]) for r in last) / len(last)

        rewards = list(cfg["rewards"])
        if "length_reward" in cfg:
            rewards.append("length({budget}, {alpha})".format(**cfg["length_reward"]))
        hours = sum(float(r["step_time"]) for r in log) / 3600
        lines.append(
            f"| {run} | {Path(cfg['base_model']).name} | {log[-1]['step']} | {cfg['grpo']['learning_rate']} "
            f"| {', '.join(rewards)} | 1x T4 | {hours:.1f} h (steps only) "
            f"| last 25 steps: correctness {mean('rewards/correctness_reward/mean'):.2f}, "
            f"mean length {mean('completions/mean_length'):.0f}, "
            f"truncated {100 * mean('completions/clipped_ratio'):.0f}% |"
        )
    return "\n".join(lines)


def quant_table() -> str:
    """test200 accuracy per precision: FP16 from the Kaggle HF runs, GGUFs from llama-server."""
    acc = {s["model_name"]: s for s in load_summaries("baselines", "runs", "quant") if s["subset"] == "test200"}
    sizes_file = ROOT / "results" / "quant" / "pr-0.6b-runB-gguf-sizes.json"  # same for all three models
    sizes = json.loads(sizes_file.read_text()) if sizes_file.exists() else {}
    models = ["qwen3-0.6b-base", "pr-0.6b-runA", "pr-0.6b-runB"]
    lines = [
        "| Build | File size (MB) | Base acc. | Run A acc. | Run B acc. | Run B mean tokens |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, suffix, size_key in [("FP16", "", "f16"), ("Q8_0", "-Q8_0", "Q8_0"), ("Q4_K_M", "-Q4_K_M", "Q4_K_M")]:
        cells = [f"{100 * acc[m + suffix]['accuracy']:.1f}" if m + suffix in acc else "" for m in models]
        b = acc.get("pr-0.6b-runB" + suffix)
        tokens = f"{b['mean_completion_tokens']:.0f}" if b else ""
        lines.append(f"| {label} | {sizes.get(size_key, '')} | {' | '.join(cells)} | {tokens} |")
    lines.append("| MLC q4f16_1 (browser, 5 samples) |  |  |  |  |  |")  # T17 fills this from results/web
    return "\n".join(lines)


def headline_table() -> str:
    """README's first table: FP16 on test500, the numbers the project is judged on."""
    rows = {s["model_name"]: s for s in load_summaries("baselines", "runs") if s["subset"] == "test500"}
    lines = [
        "| Model | GSM8K test500 accuracy | Mean answer tokens | % cut off at 768 |",
        "| --- | --- | --- | --- |",
    ]
    for name, label in [("qwen3-0.6b-base", "Qwen3-0.6B (base)"), ("pr-0.6b-runA", "Run A: GRPO"),
                        ("pr-0.6b-runB", "Run B: GRPO + length reward")]:
        if s := rows.get(name):
            lines.append(f"| {label} | {100 * s['accuracy']:.1f} ± {100 * s['stderr']:.1f} "
                         f"| {s['mean_completion_tokens']:.0f} | {s['pct_truncated']} |")
    return "\n".join(lines)


def ondevice_table() -> str:
    """Laptop rows from results/native/<build>/summary.json (scripts/bench_native.sh);
    browser rows from the Copy-stats lines in results/web/*.jsonl (docs/08)."""
    lines = [
        "| Device | Runtime | Build | Prefill tok/s | Decode tok/s | Median time to answer (s) | Peak RAM (MB) | Accuracy (50) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, label in [("qwen3-0.6b-base-Q4_K_M", "base Q4_K_M"), ("pr-0.6b-runA-Q4_K_M", "Run A Q4_K_M"),
                        ("pr-0.6b-runB-Q4_K_M", "Run B Q4_K_M"), ("pr-0.6b-runB-Q8_0", "Run B Q8_0")]:
        path = ROOT / "results" / "native" / name / "summary.json"
        s = json.loads(path.read_text()) if path.exists() else None
        cells = ([s["prefill_tok_s"], s["decode_tok_s"], s["median_time_to_answer_s"], s["peak_ram_mb"],
                  f"{100 * s['accuracy_50']:.0f}"] if s else [""] * 5)
        lines.append(f"| Laptop | llama.cpp CPU, 4 threads | {label} | " + " | ".join(map(str, cells)) + " |")
    for file, device in [("laptop_stats.jsonl", "Laptop"), ("phone_stats.jsonl", "Friends' phones")]:
        path = ROOT / "results" / "web" / file
        runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        if runs:
            tok_s = statistics.median(r["tok_s"] for r in runs)
            secs = statistics.median(r["total_ms"] for r in runs) / 1000
            device += f" ({len({r['device'] for r in runs})} devices)" if file.startswith("phone") else ""
            cells = f"— | {tok_s:.1f} | {secs:.1f} |  | —"
        else:
            cells = "— |  |  |  | —"
        lines.append(f"| {device} | Browser WebGPU | Run B MLC q4f16_1 | {cells} |")
    return "\n".join(lines)


def main() -> None:
    doc = DOC.read_text()
    doc = replace_block(doc, "accuracy", accuracy_table(load_summaries("baselines", "runs")))
    doc = replace_block(doc, "validation", validation_table())
    doc = replace_block(doc, "quant", quant_table())
    doc = replace_block(doc, "ondevice", ondevice_table())
    doc = replace_block(doc, "training", training_table())
    DOC.write_text(doc)
    # README shows the same generated tables, results first (T19).
    readme = ROOT / "README.md"
    text = readme.read_text()
    for name, table in [("headline", headline_table()), ("quant", quant_table()), ("ondevice", ondevice_table())]:
        text = replace_block(text, name, table)
    readme.write_text(text)
    print(f"updated {DOC.relative_to(ROOT)} and README.md")


if __name__ == "__main__":
    main()
