"""Kaggle T13: GRPO Run B, 120 steps on merged Run A + length reward (docs/06).

Needs run_a in kernel_sources and results/runs/pr-0.6b-runA/best_checkpoint.txt committed.

No secrets: checkpoints land in /kaggle/working/outputs/run_b and become this notebook's
output, which later kernels attach via kernel_sources (see kaggle_io.py).
"""

import subprocess
import sys

CONFIG = "run_b"
REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't saved as output
WORK = "/kaggle/working"


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone --depth 1 {REPO} {CODE}")
sh(f"bash {CODE}/training/kaggle/install_train.sh {CODE}")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("pip list 2>/dev/null | grep -i -E '^(torch|transformers|trl|unsloth|unsloth_zoo|vllm|peft|datasets|accelerate) '"
   f" | tee {WORK}/versions.txt")
sys.path.insert(0, f"{CODE}/training/kaggle")
from kaggle_io import merged_run_a  # noqa: E402

merged_run_a(CODE)  # -> /tmp/pr-0.6b-runA, the base_model in run_b.yaml
sh(f"python {CODE}/training/grpo_train.py --config {CODE}/training/configs/{CONFIG}.yaml "
   f"--output-dir {WORK}/outputs/{CONFIG}")
