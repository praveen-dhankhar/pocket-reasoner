"""GRPO training entry point (docs/06). Runs on a Kaggle GPU via training/kaggle/<run>/.

Every hyperparameter lives in training/configs/*.yaml. The `grpo:` section is
passed straight to trl.GRPOConfig, so its keys are TRL's own parameter names.
"""

import argparse
import importlib.util
from pathlib import Path

import yaml

from pocket_reasoner.rewards import correctness_reward, format_reward, make_length_reward

REWARDS = {"correctness": correctness_reward, "format": format_reward}
REQUIRED = [
    "base_model", "tokenizer", "max_seq_length", "fast_inference",
    "gpu_memory_utilization", "lora_r", "lora_alpha", "rewards", "hub_repo", "grpo",
]
MAX_PROMPT_TOKENS = 264  # longest rendered GSM8K prompt (train and test), measured Dec 16


def check_config(cfg: dict) -> None:
    """Fail on the laptop, not after 20 minutes of Kaggle setup."""
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config missing keys: {missing}")
    unknown = set(cfg["rewards"]) - set(REWARDS)
    if unknown:
        raise ValueError(f"unknown rewards: {unknown}")
    g = cfg["grpo"]
    if (g["per_device_train_batch_size"] * g["gradient_accumulation_steps"]) % g["num_generations"]:
        raise ValueError("batch size x grad accum must be divisible by num_generations")
    if cfg["max_seq_length"] < MAX_PROMPT_TOKENS + g["max_completion_length"]:
        raise ValueError("max_seq_length must fit the longest prompt plus max_completion_length")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-dir", help="default: outputs/<config name>")
    ap.add_argument("--resume-from", help="checkpoint folder to resume from")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    check_config(cfg)

    # Unsloth must be imported before trl/transformers so its patches apply.
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from huggingface_hub import whoami
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from pocket_reasoner.data import load_grpo_train

    hf_user = whoami()["name"]  # from HF_TOKEN; no separate HF_USER secret needed
    fast = cfg["fast_inference"]
    if fast == "auto":  # vLLM rollouts only where vLLM imports (no vLLM build supports the T4)
        fast = importlib.util.find_spec("vllm") is not None
    print(f"fast_inference (vLLM rollouts): {fast}", flush=True)

    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"].replace("HF_USER", hf_user),
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=False,  # 16-bit LoRA: a 0.6B model fits easily, no quantization noise
        fast_inference=fast,
        max_lora_rank=cfg["lora_r"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # Prompts and length counts use the BASE tokenizer, exactly like the eval
    # harness; Unsloth's tokenizer (same vocab) is only the trainer's processing class.
    base_tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    train = load_grpo_train(base_tok)
    print("=== first training prompt ===\n" + train[0]["prompt"] + "=== end prompt ===", flush=True)

    reward_funcs = [REWARDS[name] for name in cfg["rewards"]]
    if "length_reward" in cfg:
        reward_funcs.append(make_length_reward(base_tok, **cfg["length_reward"]))

    bf16 = is_bfloat16_supported()  # T4 has no bf16: train in fp16 there
    grpo_args = GRPOConfig(
        **cfg["grpo"],
        bf16=bf16,
        fp16=not bf16,
        output_dir=args.output_dir or f"outputs/{Path(args.config).stem}",
        push_to_hub=True,
        hub_model_id=f"{hf_user}/{cfg['hub_repo']}",
        # Every checkpoint goes to the Hub: a dropped session can resume, and
        # validation-based selection (T12) can score each one.
        hub_strategy="all_checkpoints",
        hub_private_repo=True,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train,
    )
    trainer.train(resume_from_checkpoint=args.resume_from)


if __name__ == "__main__":
    main()
