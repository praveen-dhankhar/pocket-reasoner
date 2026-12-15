"""Kaggle T8: 10-step GRPO smoke run (docs/06).

No secrets: checkpoints land in /kaggle/working/outputs/smoke and become this notebook's
output, which later kernels attach via kernel_sources (see kaggle_io.py).
"""

import subprocess

CONFIG = "smoke"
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
sh(f"python {CODE}/training/grpo_train.py --config {CODE}/training/configs/{CONFIG}.yaml "
   f"--output-dir {WORK}/outputs/{CONFIG}")
