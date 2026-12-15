"""Rebuild the tables in docs/11-results.md from results/**/summary.json.

Only text between <!-- BEGIN:name --> and <!-- END:name --> changes. Tables
whose results don't exist yet (quant, ondevice, training) are added here by the
task that first produces them.
"""

import json
import re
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


def main() -> None:
    doc = DOC.read_text()
    doc = replace_block(doc, "accuracy", accuracy_table(load_summaries("baselines", "runs")))
    doc = replace_block(doc, "validation", validation_table())
    DOC.write_text(doc)
    print(f"updated {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
