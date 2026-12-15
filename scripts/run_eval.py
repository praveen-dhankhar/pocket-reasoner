"""CLI around eval.harness. See docs/05-eval-harness-spec.md for every flag."""

import argparse
import json

from transformers import AutoTokenizer

from pocket_reasoner.data import load_problems
from pocket_reasoner.eval.backends import HFBackend, OpenAIBackend
from pocket_reasoner.eval.harness import run_eval


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["openai", "hf"], required=True)
    ap.add_argument("--base-url", help="openai backend, e.g. http://localhost:8080/v1")
    ap.add_argument("--model-path", help="hf backend: HF repo id or local path")
    ap.add_argument("--adapter-path", help="hf backend: LoRA checkpoint folder to apply on --model-path")
    ap.add_argument("--model-name", required=True, help="label written into summary.json")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B", help="always the BASE model's")
    ap.add_argument("--dataset", choices=["gsm8k"], default="gsm8k")
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--subset", choices=["all", "val", "val200", "test500", "test200"], default="all")
    ap.add_argument("--limit", type=int, help="debug only: first N problems")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--concurrency", type=int, default=1, help="openai backend parallel requests")
    ap.add_argument("--batch-size", type=int, default=8, help="hf backend batch size")
    ap.add_argument("--thinking", action="store_true", help="baseline only: Qwen3 thinking mode on")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    problems = load_problems(args.split, args.subset)[: args.limit]
    if args.backend == "openai":
        if not args.base_url:
            ap.error("--base-url is required for --backend openai")
        backend = OpenAIBackend(args.base_url, args.model_name, args.concurrency)
    else:
        if not args.model_path:
            ap.error("--model-path is required for --backend hf")
        backend = HFBackend(args.model_path, tok, args.batch_size, args.adapter_path)

    meta = {
        "model_name": args.model_name,
        "backend": args.backend,
        "dataset": args.dataset,
        "split": args.split,
        "subset": args.subset,
        "limit": args.limit,
        "notes": args.notes,
    }
    summary = run_eval(backend, problems, tok, args.out, meta, args.max_tokens, args.thinking)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
