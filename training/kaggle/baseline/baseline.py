"""Kaggle T7: Qwen3-0.6B baselines (docs/10, docs/05).

- thinking off, val (500) and test500, one eval per T4 in parallel
- thinking on, 768-token cap, val200: documents why thinking is off

Pushed with: kaggle kernels push -p training/kaggle/baseline
Then on the laptop:
    kaggle kernels output praveendhankhar13/pocket-reasoner-baseline -p /tmp/kout
    cp -R /tmp/kout/results/. results/ && python scripts/summarize_results.py
"""

import subprocess

REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't downloaded as output
OUT = "/kaggle/working/results/baselines"


def sh(cmd: str, check: bool = True) -> int:
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check).returncode


def eval_cmd(name: str, split: str, subset: str, gpu: int, extra: str = "") -> str:
    return (
        f"CUDA_VISIBLE_DEVICES={gpu} python {CODE}/scripts/run_eval.py --backend hf "
        f"--model-path Qwen/Qwen3-0.6B --model-name {name} --split {split} --subset {subset} "
        f"--batch-size 32 --out {OUT}/{name}-{subset} {extra}"
    )


sh(f"git clone --depth 1 {REPO} {CODE}")
sh(f"pip install -q -e {CODE}")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
# Download once up front so the two parallel evals don't race on the HF cache.
sh(
    "python -c \"from datasets import load_dataset; load_dataset('openai/gsm8k', 'main'); "
    "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')\""
)

# Two T4s: run both thinking-off evals side by side, one per GPU, logs to files.
sh("mkdir -p /kaggle/working/logs")
jobs = [("val", "train", 0), ("test500", "test", 1)]
procs = [
    subprocess.Popen(
        eval_cmd("qwen3-0.6b-base", split, subset, gpu)
        + f" > /kaggle/working/logs/base-{subset}.log 2>&1",
        shell=True,
    )
    for subset, split, gpu in jobs
]
codes = [p.wait() for p in procs]
for subset, _, _ in jobs:
    sh(f"tail -n 30 /kaggle/working/logs/base-{subset}.log")
assert codes == [0, 0], f"thinking-off evals failed: {codes}"

# Thinking on is EXPECTED to trip the harness's >20% unparseable guard (that is
# the finding), so its exit code is not checked; the files are written first.
sh(eval_cmd("qwen3-0.6b-base-thinking", "train", "val200", 0, "--thinking"), check=False)
