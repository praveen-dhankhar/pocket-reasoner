# 13 — Reading list

Papers, articles and docs this project relies on, in the order they're needed. "Sprint" items are the minimum before Milestone 1.

## Core concepts (read first)

| Title | Kind | Sprint? | Why |
| --- | --- | --- | --- |
| [The Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1) (Jay Alammar) | Article | Yes | Visual overview of the R1 recipe: RL with rule-based rewards |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300), GRPO section | Paper | Yes | Where GRPO is defined: group-relative advantages, no critic |
| [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783) | Paper | Yes | GRPO's length bias and the fix; decides `loss_type` |
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | Paper | | Accuracy + format rewards; R1-Zero behaviour |
| [RLHF Book: policy gradients](https://rlhfbook.com/c/06-policy-gradients) (Nathan Lambert) | Book chapter | | Math and implementation from REINFORCE to PPO to GRPO |
| [The State of RL for LLM Reasoning](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training) (Sebastian Raschka) | Article | | Tour of follow-up papers and lessons |
| [DAPO](https://arxiv.org/abs/2503.14476) | Paper | | Clip-higher, token-level loss, overlong filtering (TRL's default loss) |
| [RL for Reasoning in Small LLMs: What Works and What Doesn't](https://arxiv.org/abs/2503.16219) | Paper | | RL on a 1.5B model with a tiny budget |
| [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (Thinking Machines) | Article | | LoRA is enough for RL; learning-rate guidance |
| [L1: Controlling How Long a Reasoning Model Thinks](https://arxiv.org/abs/2503.04697) | Paper | | Length-aware RL rewards (basis of Run B) |

## Data and evaluation

| Title | Kind | Why |
| --- | --- | --- |
| [Training Verifiers to Solve Math Word Problems (GSM8K)](https://arxiv.org/abs/2110.14168) | Paper | The dataset |
| [GSM-Symbolic](https://arxiv.org/abs/2410.05229) | Paper | Testing whether gains are real reasoning (Milestone 2) |
| [qwen-grpo-r5 model card](https://huggingface.co/cmpatino/qwen-grpo-r5) | Model card | A public Qwen3-0.6B GSM8K GRPO run: settings, results, honest caveats |

## Training tools

| Title | Kind | Why |
| --- | --- | --- |
| [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide) | Docs | Low-VRAM GRPO |
| [Unsloth notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks) | Docs | Working GRPO notebooks to start from |
| [Hugging Face LLM Course: GRPO with Unsloth](https://huggingface.co/learn/llm-course/en/chapter12/6) | Tutorial | Hands-on exercise on a free T4 |
| [TRL GRPO Trainer](https://huggingface.co/docs/trl/grpo_trainer) | Docs | Every `GRPOConfig` option, loss types, reward functions |
| [TRL: LoRA Without Regret recipe](https://huggingface.co/docs/trl/main/en/lora_without_regret) | Docs | LoRA GRPO config example |
| [Kaggle API: kernels](https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels.md) | Docs | `kaggle kernels push/status/output` and `kernel-metadata.json` |

## Quantization and on-device

| Title | Kind | Why |
| --- | --- | --- |
| [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) (Maarten Grootendorst) | Article | Intuition for bit-widths, GPTQ, GGUF |
| [Quantization Hurts Reasoning?](https://arxiv.org/abs/2504.04823) | Paper | How quantization affects reasoning models; the hypothesis behind this project |
| [llama.cpp quantization study](https://arxiv.org/abs/2601.14277) | Paper | Measured comparison of GGUF quant types |
| [What Makes Low-Bit QAT Work for Reasoning LLMs?](https://arxiv.org/abs/2601.14888) | Paper | Recovering accuracy at 2–3 bits (stretch) |
| [llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) | Docs | Conversion and quantization commands |
| [llama.cpp Android docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md) | Docs | Only if you borrow an Android phone |
| [MLC: Convert model weights](https://llm.mlc.ai/docs/compilation/convert_weights.html) | Docs | Weights-only conversion, reusing a prebuilt library |
| [MLC LLM install](https://llm.mlc.ai/docs/install/mlc_llm.html) | Docs | Installing `mlc_llm` |
| [WebLLM paper](https://arxiv.org/abs/2412.15803) | Paper | How in-browser inference works |
| [WebLLM SDK docs](https://llm.mlc.ai/docs/deploy/webllm.html) | Docs | Custom models in WebLLM |
| [WebLLM repo](https://github.com/mlc-ai/web-llm) | Code | README, examples, prebuilt model list |
| [Efficient Reasoning on the Edge](https://arxiv.org/abs/2603.16867) | Paper | Qualcomm on short reasoning for phones |
| [MobileLLM-R1](https://arxiv.org/abs/2509.24945) | Paper | Sub-billion reasoning models and when RL helps |

## Interview questions this list should prepare you for

1. What is the advantage in GRPO, and why is there no critic?
2. Why does TRL default the KL coefficient to 0, and what do you lose?
3. What is GRPO's length bias, and how does `dr_grpo` remove it?
4. Why does LoRA work well for RL specifically?
5. Why might quantization hurt reasoning models more than chat models?
6. How did you make sure your gains weren't from tuning on the test set?
