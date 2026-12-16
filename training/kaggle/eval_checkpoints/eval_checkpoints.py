"""Kaggle T12: score every saved checkpoint of a run on val (500), greedy (docs/06).

Set RUN. kernel-metadata.json "kernel_sources" must list that run's training kernel
(for run_b also run-a, plus best_checkpoint.txt for Run A committed). No secrets. Then on the laptop:

    kaggle kernels output praveendhankhar13/pocket-reasoner-eval-checkpoints -p /tmp/kout
    cp -R /tmp/kout/results/. results/
    python scripts/select_checkpoint.py results/runs/pr-0.6b-runA
"""

import subprocess
import sys
from pathlib import Path

RUN = "run_a"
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
sh(f"mkdir -p {WORK}/logs")
sys.path.insert(0, f"{CODE}/training/kaggle")
from huggingface_hub import snapshot_download  # noqa: E402
from kaggle_io import MODEL_NAMES, checkpoints, merged_run_a  # noqa: E402

model_name = MODEL_NAMES[RUN]
snapshot_download("Qwen/Qwen3-0.6B")  # once, so parallel evals don't race on the cache
base = "Qwen/Qwen3-0.6B" if RUN == "run_a" else merged_run_a(CODE)  # what the LoRA was trained on
# Skip checkpoints whose results are already committed: a rerun after a crash costs only what's left.
done = Path(CODE, "results/runs", model_name, "checkpoints")
ckpts = [c for c in checkpoints(RUN) if not (done / c.name / "summary.json").exists()]
print("checkpoints:", [c.name for c in ckpts], flush=True)


def eval_cmd(ckpt: Path, gpu: int) -> str:
    return (
        f"CUDA_VISIBLE_DEVICES={gpu} python {CODE}/scripts/run_eval.py --backend hf "
        f"--model-path {base} --adapter-path {ckpt} --model-name {model_name}@{ckpt.name} "
        f"--split train --subset val --batch-size 32 "
        f"--out {WORK}/results/runs/{model_name}/checkpoints/{ckpt.name} "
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
