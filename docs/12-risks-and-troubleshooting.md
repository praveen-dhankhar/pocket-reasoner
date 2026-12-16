# 12 — Risks and troubleshooting

Check here before changing code when something looks wrong.

## Risk table

| Risk | Sign | Fix |
| --- | --- | --- |
| Small GSM8K gain | Run A within about 2 standard errors of base | Lead with tokens per answer and quantization robustness; in Milestone 2 add MATH-500 and the perturbed set |
| No learning signal | Reward std within groups near 0; reward flat | Filter training data to medium difficulty (problems the base model solves sometimes, not always or never); raise `num_generations`; or a short SFT warm-up on ~200 correctly formatted examples |
| Reward hacking | Training reward rises, `val` accuracy flat | Read completions, add the case to tests, tighten parser/reward, re-run smoke |
| Length reward hurts hard problems | Run B accuracy drops on long-solution problems | Check accuracy by gold-solution step count; raise budget or lower α |
| Runaway reasoning | % truncated climbs; length near 768 | Keep thinking off; keep `mask_truncated_completions=True`; start Run B earlier |
| Environment clashes | Unsloth / vLLM / TRL / transformers version errors on T4 | Start from a working Unsloth GRPO notebook; pin versions once it runs (`VERSIONS.md`); separate training and export envs; set `fast_inference=False` if vLLM breaks; rent an L4 for the final run (ask owner) |
| Out of memory on T4 | CUDA OOM during generation | Lower `gpu_memory_utilization`; `num_generations` 4; `max_completion_length` 512 |
| Session time limits | Kaggle/Colab disconnects mid-run | Checkpoints every 50 steps saved as notebook output (`/kaggle/working/outputs`); keep each session's steps under the 12 h limit, and resume in a new kernel that attaches the old output (`--resume-from`) |
| Test-set leakage | A choice was made after looking at test numbers | Re-decide on `val` only; note it in `11-results.md` |
| Prompt mismatch across backends | Q8_0 completions differ a lot from FP16; many unparseable answers | Harness renders the prompt itself and uses `/v1/completions`; print and diff the rendered prompts |
| Thinking turns back on | Output starts with long `<think>` content | Check `enable_thinking=False` in every path: training, harness, WebLLM |
| UI scope creep | Polishing the demo before results tables are filled | Plain demo first; polish after the README is drafted |
| No WebGPU / no `shader-f16` | WebLLM fails to load | Clear message; Milestone 2 q4f32_1 fallback build |
| MLC library mismatch | WebLLM errors loading the custom weights | Match `context_window_size` / `prefill_chunk_size` / conv template to the prebuilt Qwen3-0.6B config; compile your own library only as a last resort |

## Troubleshooting by symptom

### Correctness reward is always 0 in the smoke run

1. Print 5 raw completions. Is there an `ANSWER:` line at all?
2. If not: is thinking off? Is the system prompt included? Is `max_completion_length` too small (256 in smoke can truncate)?
3. If yes but reward 0: test `parse_answer` and `is_correct` on those exact strings; check the `answer` column holds floats, not the raw GSM8K text.

### Format reward never reaches 0.2

The model writes the answer in another form (`**Answer:** 42`, `\boxed{42}`). Check the system prompt is actually being sent. Don't loosen the parser to accept many formats; the format reward exists to teach one.

### Loss or rewards go NaN

fp16 overflow on T4. Lower the learning rate, keep gradient clipping on (TRL default `max_grad_norm`), and check Unsloth isn't trying bf16 on a T4.

### vLLM won't install or crashes on T4

Set `fast_inference=False` and continue with HF generation. Slower but works. Note it in `VERSIONS.md`.

### peft: "Found an incompatible version of torchao"

- Kaggle's image has torchao 0.10; peft refuses to load a LoRA while torchao < 0.16 is installed. The eval and merge kernels run `pip uninstall -y torchao` (we don't use it).

### `import tvm` / `mlc_llm` dies with exit 137 on macOS

- Crash report: `SIGKILL (Code Signature Invalid)`. `codesign -v` on `site-packages/tvm/lib/*.dylib` says "invalid signature (code or signature have been modified)" (mlc-ai-nightly-cpu 0.26.dev246, Dec 16). macOS kills any process that maps those pages.
- Fix used: run MLC on Kaggle (`training/kaggle/mlc/`, Linux has no such check). There the CPU wheels segfault in TVM's LLVM JIT at "Compiling quantize function" (Dec 16), so the kernel uses the CUDA wheels on a T4 (MLC's own published conversion logs run on cuda). Same segfault there, in `tvm::ffi::ReprPrint`: `mlc-ai-nightly` 0.26.dev246 declares `apache-tvm-ffi>=0.1.13` with no cap and pip installs 0.1.16, so the kernel pins 0.1.13. Re-signing the dylibs ad hoc would also work but overrides macOS's integrity check; the owner chose Kaggle.

### llama.cpp converter: `'list' object has no attribute 'keys'`

- transformers 5 `tokenizer.save_pretrained` writes `extra_special_tokens` as a list; the converter's transformers 4.57 expects a dict. `merge_lora.py` now copies Qwen's tokenizer files byte for byte (a test checks this).

### MLC `convert_weight`: `missing 1 required positional argument: 'rope_theta'`

- transformers 5 saves `rope_theta` inside `rope_parameters`. `export_mlc.sh` adds the top-level key back. llama.cpp reads the new form (its "Unknown RoPE type: default" warning is harmless: the GGUF has `rope.freq_base = 1000000`). MLC also needs a writable source folder (it writes `model.safetensors.index.json`), so the Kaggle kernel copies the model to `/tmp`.

### `kaggle kernels push` fails

- 400 errors often mean the `id` slug doesn't match the `title`; keep them consistent.
- `get_secret` raises `ConnectionError` (HTTP 400): the secret isn't reaching a CLI-pushed kernel. The pipeline avoids Kaggle Secrets for this reason (docs/06).
- If it keeps failing, upload the notebook manually and move on.

### llama-server answers look different from vLLM

- Confirm the harness used `/v1/completions` with a pre-rendered prompt for both.
- Confirm the GGUF was converted from the merged model, not the base.
- Compare Q8_0 (should be near-identical) before blaming Q4.

### WebLLM answers differ from the harness

Small differences between runtimes are normal (different kernels, q4f16_1 vs Q4_K_M). Investigate if more than one of five samples differs, or if the output format changes (likely thinking or system prompt).

## When to stop and ask the owner

- Any spend (rented GPU).
- Making a repo or model public.
- Changing the model, prompt text, answer format, reward definitions or splits.
- A result that contradicts the hypothesis (that's fine, but they should know early).
