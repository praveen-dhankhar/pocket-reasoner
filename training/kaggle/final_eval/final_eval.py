"""Kaggle T15: final FP16 accuracy on test500 and test200 (docs/05, docs/10).

Test data is touched only here, after each run's checkpoint was chosen on val (CLAUDE.md rule 3).
test200 is a subset of test500; it is scored separately so FP16 shares the exact problems
of the Q8_0/Q4_K_M runs (docs/05). Results already committed are skipped, so adding
"run_b" later only costs Run B's two evals. No secrets. Then on the laptop:

    kaggle kernels output praveendhankhar13/pocket-reasoner-final-eval -p /tmp/kout --file-pattern '^results/'
    cp -R /tmp/kout/results/. results/ && python scripts/summarize_results.py
"""

import glob
import subprocess
import sys
from pathlib import Path

RUNS = ["base", "run_a"]  # add "run_b" once the merge kernel has run with RUN="run_b" (T14)
SUBSETS = ["test500", "test200"]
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
from kaggle_io import INPUT, MODEL_NAMES, merged_run_a  # noqa: E402

snapshot_download("Qwen/Qwen3-0.6B")  # once, so parallel evals don't race on the cache
NAMES = {"base": "qwen3-0.6b-base", **MODEL_NAMES}


def model_path(run: str) -> str:
    if run == "base":
        return "Qwen/Qwen3-0.6B"
    if run == "run_a":
        return merged_run_a(CODE)  # same fp32 merge as the merge kernel (50/50 check)
    found = glob.glob(f"{INPUT}/**/{NAMES[run]}/config.json", recursive=True)
    if not found:
        sys.exit(f"no merged {NAMES[run]}: run the merge kernel with RUN={run!r} first")
    return found[0].rsplit("/", 1)[0]


jobs = []
for run in RUNS:
    kind = "baselines" if run == "base" else "runs"
    for subset in SUBSETS:
        name = f"{NAMES[run]}-{subset}"
        if Path(CODE, "results", kind, name, "summary.json").exists():
            print(f"skip {name}: already committed", flush=True)
            continue
        jobs.append(
            f"python {CODE}/scripts/run_eval.py --backend hf --model-path {model_path(run)} "
            f"--model-name {NAMES[run]} --split test --subset {subset} --batch-size 32 "
            f"--out {WORK}/results/{kind}/{name} > {WORK}/logs/{name}.log 2>&1"
        )

# Two T4s: alternate jobs between GPUs; each GPU runs its share one after another.
queues = [jobs[0::2], jobs[1::2]]
procs = [
    subprocess.Popen(" && ".join(f"CUDA_VISIBLE_DEVICES={gpu} {j}" for j in q), shell=True)
    for gpu, q in enumerate(queues)
    if q
]
codes = [p.wait() for p in procs]
sh(f"tail -n 12 {WORK}/logs/*.log")
assert all(c == 0 for c in codes), f"an eval failed: {codes}"
