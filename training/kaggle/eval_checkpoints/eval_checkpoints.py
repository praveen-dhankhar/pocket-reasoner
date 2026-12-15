"""Kaggle T12: score every saved checkpoint of a run on val (500), greedy (docs/06).

Edit MODEL_NAME / BASE / CKPT_REPO for Run B. Needs the HF_TOKEN Kaggle Secret
(checkpoint repos are private). Then on the laptop:

    kaggle kernels output praveendhankhar13/pocket-reasoner-eval-checkpoints -p /tmp/kout
    cp -R /tmp/kout/results/. results/
    python scripts/select_checkpoint.py results/runs/pr-0.6b-runA
"""

import os
import subprocess
from pathlib import Path

MODEL_NAME = "pr-0.6b-runA"
BASE = "Qwen/Qwen3-0.6B"  # Run B: "HF_USER/pocket-reasoner-0.6b-runA" (merged Run A)
CKPT_REPO = "HF_USER/pocket-reasoner-0.6b-runA-ckpts"
REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't downloaded as output
WORK = "/kaggle/working"


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


from kaggle_secrets import UserSecretsClient  # noqa: E402

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # never printed

sh(f"git clone --depth 1 {REPO} {CODE}")
sh(f"pip install -q -e {CODE} peft")
sh(f"mkdir -p {WORK}/logs")

from huggingface_hub import snapshot_download, whoami  # noqa: E402

user = whoami()["name"]
base = BASE.replace("HF_USER", user)
# Adapters only: optimizer states would multiply the download for nothing.
local = snapshot_download(CKPT_REPO.replace("HF_USER", user), allow_patterns=["checkpoint-*/adapter_*"])
ckpts = sorted(Path(local).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
print("checkpoints:", [c.name for c in ckpts], flush=True)
snapshot_download(base)  # once, so parallel evals don't race on the cache


def eval_cmd(ckpt: Path, gpu: int) -> str:
    return (
        f"CUDA_VISIBLE_DEVICES={gpu} python {CODE}/scripts/run_eval.py --backend hf "
        f"--model-path {base} --adapter-path {ckpt} --model-name {MODEL_NAME}@{ckpt.name} "
        f"--split train --subset val --batch-size 32 "
        f"--out {WORK}/results/runs/{MODEL_NAME}/checkpoints/{ckpt.name} "
        f"> {WORK}/logs/{ckpt.name}.log 2>&1"
    )


# Two T4s: score checkpoints two at a time, one per GPU.
for i in range(0, len(ckpts), 2):
    pair = ckpts[i : i + 2]
    procs = [subprocess.Popen(eval_cmd(c, gpu), shell=True) for gpu, c in enumerate(pair)]
    codes = [p.wait() for p in procs]
    for c in pair:
        sh(f"tail -n 25 {WORK}/logs/{c.name}.log")
    assert codes == [0] * len(pair), f"eval failed for {[c.name for c in pair]}: {codes}"
