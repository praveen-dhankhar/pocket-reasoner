"""Kaggle T6 + T5 acceptance: GPU name, package versions, then a 5-problem harness run.

Pushed with: kaggle kernels push -p training/kaggle/env_check
"""

import subprocess

REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't downloaded as output


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone --depth 1 {REPO} {CODE}")
sh(f"pip install -q -e {CODE}")
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh(
    "python -c \"import sys, torch, transformers, datasets; "
    "print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda); "
    "print('transformers', transformers.__version__); print('datasets', datasets.__version__)\""
)
sh(
    f"python {CODE}/scripts/run_eval.py --backend hf --model-path Qwen/Qwen3-0.6B "
    "--model-name qwen3-0.6b-base --split train --subset val --limit 5 "
    "--out /kaggle/working/t5-limit5"
)
