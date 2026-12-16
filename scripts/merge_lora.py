"""Merge a LoRA checkpoint into its base model, save FP16 safetensors, check, push (docs/07 §1).

The check compares greedy answers on the first N val problems: base + adapter (merged
in memory, exactly how checkpoint selection scored it) vs the saved merged folder.
Fewer than 96% identical answers (48/50) exits non-zero BEFORE anything is pushed.

  python scripts/merge_lora.py --base Qwen/Qwen3-0.6B --adapter <checkpoint dir> \
      --out build/pr-0.6b-runA --check 50 --push HF_USER/pocket-reasoner-0.6b-runA
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pocket_reasoner.answer import parse_answer
from pocket_reasoner.data import load_problems
from pocket_reasoner.eval.backends import HFBackend
from pocket_reasoner.prompt import render_prompt

TOKENIZER = "Qwen/Qwen3-0.6B"  # always the original: the chat template must not change
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]


def copy_tokenizer(out: str) -> None:
    """Copy Qwen's tokenizer files byte for byte instead of tokenizer.save_pretrained:
    transformers 5 re-serializes tokenizer_config.json (extra_special_tokens as a list),
    which transformers 4.x in llama.cpp's converter can't read (Dec 16, docs/12)."""
    from huggingface_hub import snapshot_download

    src = snapshot_download(TOKENIZER, allow_patterns=TOKENIZER_FILES)
    for name in TOKENIZER_FILES:
        shutil.copy(Path(src, name), Path(out, name))


def merge(base: str, adapter: str | None, out: str) -> None:
    # fp32 for the merge itself so W + BA is rounded once, at save time, not twice.
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    if adapter:  # no adapter: base gets the same FP16 save, so all GGUFs are built alike
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.to(torch.float16).save_pretrained(out)  # FP16, the input llama.cpp and MLC expect
    copy_tokenizer(out)
    print(f"merged -> {out}", flush=True)


def check(base: str, adapter: str, out: str, n: int) -> None:
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    prompts = [render_prompt(p["question"], tok) for p in load_problems("train", "val")[:n]]
    answers = []
    for kw in ({"model_path": base, "adapter_path": adapter}, {"model_path": out}):
        backend = HFBackend(tokenizer=tok, batch_size=25, **kw)  # 25 x ~1k tokens fits a T4
        answers.append([parse_answer(g.text) for g in backend.generate(prompts, max_tokens=768)])
        del backend
    same = sum(a == b for a, b in zip(*answers))
    print(f"merge check: {same}/{n} identical answers (need {0.96 * n:.0f})", flush=True)
    if same < 0.96 * n:
        sys.exit("merge check FAILED: suspect dtype, base model or tokenizer, not the adapter")


def push(out: str, repo: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    repo = repo.replace("HF_USER", api.whoami()["name"])
    api.create_repo(repo, private=True, exist_ok=True)  # private until the owner says otherwise
    api.upload_folder(folder_path=out, repo_id=repo, commit_message="merged FP16 weights")
    print(f"pushed -> {repo}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base model the adapter was trained on")
    ap.add_argument("--adapter", help="LoRA checkpoint folder; omit to re-save the base alone. "
                    "Qwen's file stores the tied embedding twice (lm_head == embed_tokens); "
                    "this drops the copy, so base's GGUF isn't 296 MiB bigger than A/B's")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", type=int, default=50, help="val problems to compare; 0 skips")
    ap.add_argument("--push", help="HF repo id to upload to (HF_USER is replaced)")
    args = ap.parse_args()
    merge(args.base, args.adapter, args.out)
    if args.check and args.adapter:
        check(args.base, args.adapter, args.out, args.check)
    if args.push:
        push(args.out, args.push)


if __name__ == "__main__":
    main()
