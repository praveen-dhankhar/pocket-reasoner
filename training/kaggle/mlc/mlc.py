"""Kaggle T10/T16: merged FP16 model -> MLC q4f16_1 weights for WebLLM (docs/07 §4).

Runs on Kaggle, not the laptop: the macOS mlc.ai wheels ship TVM dylibs whose code
signatures were modified after signing, and macOS SIGKILLs Python on `import tvm`
(Dec 16; docs/12). Linux has no such check. CPU only: weight conversion needs no GPU.

Set RUN. kernel_sources must list the merge kernel, run with the same RUN. No secrets:
the MLC folder is this notebook's output; the laptop downloads it and uploads it to the Hub.
"""

import glob
import subprocess
import sys

RUN = "run_a"
REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't saved as output
WORK = "/kaggle/working"


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone --depth 1 {REPO} {CODE}")
# Prebuilt CPU wheels per https://llm.mlc.ai/docs/install/mlc_llm.html (nightly is the only channel).
sh("pip install -q --pre -f https://mlc.ai/wheels mlc-llm-nightly-cpu mlc-ai-nightly-cpu")
sh(f"pip list 2>/dev/null | grep -i -E 'mlc|tvm' | tee {WORK}/mlc_versions.txt")
sh("python -m mlc_llm --help")  # T10 acceptance; no console script in the nightly wheel

sys.path.insert(0, f"{CODE}/training/kaggle")
from kaggle_io import INPUT, MODEL_NAMES  # noqa: E402

name = MODEL_NAMES[RUN]  # e.g. pr-0.6b-runB
found = glob.glob(f"{INPUT}/**/{name}/config.json", recursive=True)
if not found:
    sys.exit(f"no merged {name} under {INPUT}: run the merge kernel with RUN={RUN!r} first")
src = f"/tmp/{name}"
# convert_weight writes model.safetensors.index.json next to the weights; /kaggle/input is read-only.
sh(f"cp -r {found[0].rsplit('/', 1)[0]} {src}")
out = f"{WORK}/{name.replace('pr-', 'pocket-reasoner-')}-q4f16_1-MLC"  # the Hub repo name (docs/07 §5)
sh(f"bash {CODE}/scripts/export_mlc.sh {src} {out}")
sh(f"cat {out}/mlc-chat-config.json | head -40 && du -sh {out}")
