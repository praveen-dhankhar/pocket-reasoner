"""Kaggle T13/T14: merge a run's best LoRA checkpoint and check it (docs/07 §1).

Set RUN, commit results/runs/<model>/best_checkpoint.txt (scripts/select_checkpoint.py),
and list the training kernel(s) in kernel_sources (run_b needs run-a too). No secrets:
the merged FP16 folder is this notebook's output. Upload it to the Hub from the laptop
(merge_lora.py --push, with HF_TOKEN in your own .env) when the owner decides to.
"""

import subprocess
import sys

RUN = "run_b"
REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't saved as output
WORK = "/kaggle/working"


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone --depth 1 {REPO} {CODE}")
sh(f"pip install -q -e {CODE} peft")
# Kaggle ships torchao 0.10; peft refuses to load any LoRA while torchao < 0.16 is
# installed (ImportError in dispatch_torchao, Dec 16). We never use torchao.
sh("pip uninstall -y -q torchao")
sys.path.insert(0, f"{CODE}/training/kaggle")
from kaggle_io import MODEL_NAMES, best_checkpoint, merged_run_a  # noqa: E402

base = "Qwen/Qwen3-0.6B" if RUN == "run_a" else merged_run_a(CODE)  # what the LoRA was trained on
adapter = best_checkpoint(CODE, RUN)
print(f"best {RUN} checkpoint (chosen on val): {adapter.name}", flush=True)
sh(f"python {CODE}/scripts/merge_lora.py --base {base} --adapter {adapter} "
   f"--out {WORK}/{MODEL_NAMES[RUN]} --check 50")
