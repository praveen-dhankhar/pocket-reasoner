"""Kaggle T13/T14: merge a run's best LoRA checkpoint, check it, push it (docs/07 §1).

Set RUN, commit results/runs/pr-0.6b-<RUN>/best_checkpoint.txt (from
scripts/select_checkpoint.py), then push this kernel. Needs the HF_TOKEN Kaggle Secret.
The merged repo stays private.
"""

import os
import subprocess

RUN = "runA"
BASES = {  # what each run's LoRA was trained on (docs/06)
    "runA": "Qwen/Qwen3-0.6B",
    "runB": "HF_USER/pocket-reasoner-0.6b-runA",  # merged Run A
}
REPO = "https://github.com/praveen-dhankhar/pocket-reasoner.git"
CODE = "/tmp/pocket-reasoner"  # outside /kaggle/working so it isn't downloaded as output


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


from kaggle_secrets import UserSecretsClient  # noqa: E402

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # never printed

sh(f"git clone --depth 1 {REPO} {CODE}")
sh(f"pip install -q -e {CODE} peft")

from huggingface_hub import snapshot_download, whoami  # noqa: E402

user = whoami()["name"]
best = open(f"{CODE}/results/runs/pr-0.6b-{RUN}/best_checkpoint.txt").readline().strip()
print(f"best {RUN} checkpoint (chosen on val): {best}", flush=True)
ckpts = snapshot_download(f"{user}/pocket-reasoner-0.6b-{RUN}-ckpts", allow_patterns=[f"{best}/adapter_*"])
sh(
    f"python {CODE}/scripts/merge_lora.py --base {BASES[RUN].replace('HF_USER', user)} "
    f"--adapter {ckpts}/{best} --out /tmp/pr-0.6b-{RUN} --check 50 "
    f"--push {user}/pocket-reasoner-0.6b-{RUN}"
)
