# 06 — Training spec (GRPO)

Two runs. **Run A** raises accuracy with correctness + format rewards. **Run B** continues from Run A's best checkpoint and adds the length reward, aiming for the same accuracy with fewer tokens. A 10-step smoke run comes first.

Before writing any training code, check the current [Unsloth GRPO notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks) and [TRL GRPO Trainer docs](https://huggingface.co/docs/trl/grpo_trainer). Parameter names below were correct in December 2026 but move between versions.

## Background (why GRPO works the way it does)

- GRPO samples a group of G answers per question, scores each with the reward functions, and uses each answer's reward relative to the group (minus the group mean; the original also divides by the group standard deviation) as its advantage. No value network. See [DeepSeekMath](https://arxiv.org/abs/2402.03300).
- The original loss normalizes by each answer's length, which biases training toward long wrong answers. [Dr. GRPO](https://arxiv.org/abs/2503.20783) fixes this; TRL exposes it as `loss_type="dr_grpo"`.
- [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) shows LoRA matches full fine-tuning for RL even at small ranks and wants roughly 10× the full fine-tuning learning rate.

## Hardware and runtime

- Kaggle T4 (16 GB) or P100. fp16 on T4 (no bf16).
- Unsloth with `fast_inference=True` (vLLM rollouts) if vLLM installs; otherwise `fast_inference=False`.
- Checkpoints every 50 steps, pushed to the Hugging Face Hub so a disconnected session can resume.

## Hyperparameters

Values live in `training/configs/*.yaml`; `grpo_train.py` reads them.

| Setting | Smoke | Run A | Run B | Why |
| --- | --- | --- | --- | --- |
| Base model | Qwen/Qwen3-0.6B | Qwen/Qwen3-0.6B | merged Run A (best ckpt) | Sprint model; more headroom than 1.7B |
| LoRA rank / alpha | 32 / 64 | 32 / 64 | 32 / 64 | RL needs little capacity |
| LoRA targets | q,k,v,o,gate,up,down proj | same | same | All linear layers |
| Learning rate | 5e-5 | 5e-5 | 2e-5 | TRL's LoRA GRPO example uses 5e-5; lower for the fine-tune |
| LR schedule | constant | constant, 10 warmup steps | constant | Keep it simple |
| `num_generations` | 4 | 8 | 8 | Group size; TRL default is 8 |
| `per_device_train_batch_size` | 4 | 8 | 8 | Must make the effective batch divisible by `num_generations` |
| `gradient_accumulation_steps` | 1 | 4 | 4 | 4 questions × 8 answers per step |
| `max_completion_length` | 256 | 768 | 768 | Public GSM8K run used 768 |
| `loss_type` | `dr_grpo` | `dr_grpo` | `dr_grpo` | Removes length bias; TRL's default is `dapo` |
| `scale_rewards` | `"none"` | `"none"` | `"none"` | Dr. GRPO recommends no std scaling |
| `beta` (KL) | 0.0 | 0.0 | 0.0 | TRL default; no reference model, less memory |
| `mask_truncated_completions` | True | True | True | DAPO overlong filtering |
| `temperature` | 1.0 | 1.0 | 1.0 | Diversity within each group |
| `max_steps` | 10 | 250 | 120 | Public 0.6B run plateaued after ~250 steps |
| `save_steps` | 5 | 50 | 30 | |
| Reward funcs | correctness, format | correctness, format | correctness, format, length(256, 0.5) | |

If you hit out-of-memory: lower `gpu_memory_utilization`, then `num_generations` to 4, then `max_completion_length` to 512.

## `training/grpo_train.py` sketch

```python
import argparse, yaml
from unsloth import FastLanguageModel          # import before trl/transformers
from trl import GRPOConfig, GRPOTrainer
from pocket_reasoner.data import load_grpo_train
from pocket_reasoner.rewards import correctness_reward, format_reward, make_length_reward

cfg = yaml.safe_load(open(args.config))

model, tok = FastLanguageModel.from_pretrained(
    model_name=cfg["base_model"],
    max_seq_length=cfg["max_seq_length"],        # prompt + completion + margin, e.g. 1280
    load_in_4bit=False,                          # 16-bit LoRA
    fast_inference=cfg["fast_inference"],        # vLLM rollouts if available
    max_lora_rank=cfg["lora_r"],
    gpu_memory_utilization=cfg["gpu_memory_utilization"],
)
model = FastLanguageModel.get_peft_model(
    model, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
)

reward_funcs = [correctness_reward, format_reward]
if cfg.get("length_reward"):
    reward_funcs.append(make_length_reward(tok, **cfg["length_reward"]))

args = GRPOConfig(
    learning_rate=cfg["lr"],
    num_generations=cfg["num_generations"],
    per_device_train_batch_size=cfg["batch_size"],
    gradient_accumulation_steps=cfg["grad_accum"],
    max_completion_length=cfg["max_completion_length"],
    loss_type="dr_grpo",
    scale_rewards="none",
    beta=0.0,
    mask_truncated_completions=True,
    temperature=1.0,
    max_steps=cfg["max_steps"],
    save_steps=cfg["save_steps"],
    logging_steps=1,
    report_to=cfg.get("report_to", "none"),
    output_dir=cfg["output_dir"],
    push_to_hub=True,
    hub_model_id=cfg["hub_model_id"],
    hub_strategy="checkpoint",                    # latest checkpoint pushed for resuming
    hub_private_repo=True,
)

trainer = GRPOTrainer(
    model=model, processing_class=tok,
    reward_funcs=reward_funcs, args=args,
    train_dataset=load_grpo_train(),              # rows: {"prompt": messages, "answer": float}
)
trainer.train(resume_from_checkpoint=cfg.get("resume_from"))
```

The thinking-off chat template must apply to training prompts too (see `03-prompt-and-data-spec.md`).

**As built (T8, Dec 16):**

- Training prompts are **pre-rendered strings** from `prompt.render_prompt()` with the base tokenizer (`data.load_grpo_train`), not chat messages. Training and eval prompts are then byte-identical whatever TRL/Unsloth version does with chat templates. TRL treats them as "standard" format and passes rewards plain-string completions; `rewards._text` accepts both.
- Each YAML's `grpo:` section is passed straight to `GRPOConfig(**cfg["grpo"])`, so keys are TRL's own names. `check_config()` (run by `tests/test_configs.py`) catches bad batch/generation ratios and a `max_seq_length` too small for the longest prompt (264 tokens) plus `max_completion_length`.
- `fast_inference: auto` turns vLLM rollouts on only if vLLM imports. Unsloth's notebooks note no vLLM build supports the T4.
- No Hub and no Kaggle Secrets during training (changed Dec 16: `get_secret` returned HTTP 400 in every CLI-pushed kernel). Checkpoints are written to `/kaggle/working/outputs/<config>/checkpoint-N`, so they become the notebook's output. Later kernels list the training kernel in `kernel_sources` and find checkpoints under `/kaggle/input` (`training/kaggle/kaggle_io.py`). Kernels that need merged Run A rebuild it from the chosen checkpoint in seconds. Hub uploads happen once, at export, from the laptop. The sketch above still shows the original Hub settings; `grpo_train.py` drops them.
- `fp16`/`bf16` are set from `unsloth.is_bfloat16_supported()` (fp16 on T4).
- Kaggle installs: `training/kaggle/install_train.sh` mirrors Unsloth's T4 install cell (keeps Kaggle's torch; `transformers==5.15.1`, `trl==1.13.0`, Unsloth from git). Pin exact versions in `VERSIONS.md` after the smoke run passes.

## Kaggle workflow

Each run is a folder under `training/kaggle/` containing a notebook (or script) and `kernel-metadata.json`:

```json
{
  "id": "<kaggle-user>/pocket-reasoner-run-a",
  "title": "pocket-reasoner-run-a",
  "code_file": "run_a.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [],
  "kernel_sources": [],
  "competition_sources": []
}
```

Notebook cells:

1. Install pinned packages (from `training/kaggle/VERSIONS.md`), then `git clone https://github.com/<gh-user>/pocket-reasoner` and `pip install -e ./pocket-reasoner` (use a GitHub token from Kaggle Secrets for a private repo).
2. (As built: no secrets; see the Hub note above.)
3. Print the GPU, package versions and one rendered training prompt.
4. Run `python pocket-reasoner/training/grpo_train.py --config pocket-reasoner/training/configs/run_a.yaml`.
5. As built: `--output-dir /kaggle/working/outputs/<config>`, so checkpoints, `trainer_state.json` and `versions.txt` are all notebook output.

Commands (laptop):

```bash
kaggle kernels push -p training/kaggle/run_a          # uploads and starts the run
kaggle kernels status <kaggle-user>/pocket-reasoner-run-a
kaggle kernels output <kaggle-user>/pocket-reasoner-run-a -p results/runs/pr-0.6b-runA/kaggle_output
```

Pick the GPU with `"machine_shape": "NvidiaTeslaT4"` in `kernel-metadata.json` (or `kaggle kernels push --accelerator NvidiaTeslaT4`); that gives two T4s. The P100 is retired on Kaggle (CLI 2.2.5). Kernels here are Python scripts (`kernel_type: script`), not notebooks: they diff cleanly in git. No Kaggle Secrets are needed (see the Hub note above). If CLI pushing gives trouble, upload the notebook manually; don't burn hours on it.

## Smoke run (must pass before Run A)

- 10 steps on Qwen3-0.6B with `smoke.yaml`.
- Pass criteria: no errors; rewards are logged for every function; at least some correctness rewards are non-zero; the printed training prompt shows thinking off; a checkpoint appears in the notebook output (`outputs/smoke/checkpoint-*`; no Hub, see the note above).

## What to watch during training

| Signal | Healthy | Problem |
| --- | --- | --- |
| Reward std within groups | Clearly above 0 | Near 0 → all 8 answers score the same; no learning signal |
| Correctness reward mean | Rising, then flattening | Flat from the start → check parsing on sampled completions |
| Format reward | Saturates at 0.2 within ~25–50 steps | Stays low → prompt/format mismatch |
| Mean completion length | Stable or falling in Run B | Climbing toward 768 → runaway reasoning |
| % truncated | Low single digits | Rising → reasoning too long |
| Sampled completions | Readable step-by-step math | Gibberish, repeated lines, hedged answers |

Log 10 random completions every 50 steps (TRL's completion logging, or a callback) and read them.

## Checkpoint selection

- After each run, the `eval_checkpoints` notebook scores every saved checkpoint on `val` (500) with greedy decoding.
- Pick the best by validation accuracy; break ties by fewer mean tokens.
- Write the chosen checkpoint path and its val numbers to `results/runs/<model-name>/best_checkpoint.txt` and `summary.json`.
- Never look at test numbers to choose.

## Run B procedure

1. Merge Run A's best LoRA into the base model (`scripts/merge_lora.py`) and push it as `<hf-user>/pocket-reasoner-0.6b-runA`.
2. Train a fresh LoRA on top of the merged Run A model with `run_b.yaml` (adds the length reward).
3. Select the best Run B checkpoint on `val`. Success: accuracy within the error bar of Run A with clearly fewer mean tokens.
4. Also split `val` accuracy by the number of lines in the gold solution (a proxy for steps). Check the longest third did not drop. Budget 256 and α 0.5 are starting guesses; if hard problems suffer, raise the budget or lower α.

## Milestone 2 runs

- Same recipe on Qwen3-1.7B (`max_steps` about 300).
- Ablations on 0.6B: `loss_type` `dr_grpo` vs `dapo`; LoRA rank 1 vs 32; format reward on/off; length budget 128/256/512.
