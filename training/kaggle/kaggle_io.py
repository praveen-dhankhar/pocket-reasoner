"""Shared by Kaggle kernels after the repo is cloned: find attached checkpoints, rebuild merged Run A.

Training kernels write checkpoints to /kaggle/working/outputs/<config>/checkpoint-N. A later
kernel lists the training kernel in kernel-metadata.json "kernel_sources", and Kaggle mounts
that output under /kaggle/input. No Hub, so no HF_TOKEN secret anywhere on Kaggle.
"""

import subprocess
from pathlib import Path

INPUT = Path("/kaggle/input")
MODEL_NAMES = {"run_a": "pr-0.6b-runA", "run_b": "pr-0.6b-runB"}


def checkpoints(run: str) -> list[Path]:
    """LoRA checkpoints of an attached training kernel, by step. Glob: the mount layout varies."""
    found = {p.parent for p in INPUT.glob(f"**/outputs/{run}/checkpoint-*/adapter_config.json")}
    if not found:
        raise FileNotFoundError(f"no {run} checkpoints under {INPUT}: is its kernel in kernel_sources?")
    return sorted(found, key=lambda p: int(p.name.split("-")[1]))


def best_checkpoint(code: str, run: str) -> Path:
    """The checkpoint chosen on val by scripts/select_checkpoint.py and committed to the repo."""
    name = Path(code, "results/runs", MODEL_NAMES[run], "best_checkpoint.txt").read_text().split()[0]
    return next(c for c in checkpoints(run) if c.name == name)


def merged_run_a(code: str, out: str = "/tmp/pr-0.6b-runA") -> str:
    """Rebuild merged Run A (deterministic, seconds) instead of downloading it from the Hub."""
    if not Path(out, "config.json").exists():
        cmd = ["python", f"{code}/scripts/merge_lora.py", "--base", "Qwen/Qwen3-0.6B",
               "--adapter", str(best_checkpoint(code, "run_a")), "--out", out, "--check", "0"]
        subprocess.run(cmd, check=True)
    return out
