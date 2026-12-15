"""Kaggle T13: GRPO Run B, 120 steps on merged Run A + length reward (docs/06). Needs the HF_TOKEN Kaggle Secret attached."""

import os
import shutil
import subprocess
from pathlib import Path

CONFIG = "run_b"
REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't downloaded as output
WORK = "/kaggle/working"


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


from kaggle_secrets import UserSecretsClient  # noqa: E402

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # never printed

sh(f"git clone --depth 1 {REPO} {CODE}")
sh(f"bash {CODE}/training/kaggle/install_train.sh {CODE}")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("pip list 2>/dev/null | grep -i -E '^(torch|transformers|trl|unsloth|unsloth_zoo|vllm|peft|datasets|accelerate) '"
   f" | tee {WORK}/versions.txt")
try:
    sh(f"python {CODE}/training/grpo_train.py --config {CODE}/training/configs/{CONFIG}.yaml "
       f"--output-dir /tmp/outputs/{CONFIG}")
finally:
    # Curves live in trainer_state.json; the checkpoints themselves are on the Hub.
    for state in Path(f"/tmp/outputs/{CONFIG}").glob("*/trainer_state.json"):
        dest = Path(WORK, CONFIG, state.parent.name)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(state, dest)
