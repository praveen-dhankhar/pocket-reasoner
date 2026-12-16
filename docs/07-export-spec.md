# 07 — Export spec: merge, GGUF, MLC

Goal: turn the best Run B checkpoint into (1) merged FP16 weights, (2) GGUF files for llama.cpp, (3) an MLC q4f16_1 build for WebLLM, and measure how much accuracy each precision loses.

Background reading: [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) and [Quantization Hurts Reasoning?](https://arxiv.org/abs/2504.04823).

Run all of this in the **export env** (`.venv-export`), not the local eval env.

## 1. Merge LoRA → FP16

`scripts/merge_lora.py --base <base> --adapter <best ckpt> --out build/pr-0.6b-runB`

- Load base in FP16, load adapter with PEFT, `merge_and_unload()`, save safetensors + tokenizer. (Unsloth's `save_pretrained_merged(..., save_method="merged_16bit")` is an alternative; check current docs.)
- For Run B the base is the merged Run A model, so the final merged model contains both runs.
- Copy the tokenizer files from the original Qwen3 repo if the adapter folder lacks them; the chat template must be unchanged.
- The merge check (inside `merge_lora.py`, `--check 50`): generate greedily on 50 `val` prompts with base + adapter vs the saved merged model; at least 48/50 identical answers, else exit before pushing. As built: merges in fp32, saves FP16, always copies the tokenizer from `Qwen/Qwen3-0.6B`. The base + adapter side (`HFBackend`) also merges in fp32, so both sides hold the same weights and the check tests save, config and tokenizer (Dec 16: with an fp16 in-memory merge it scored 47/50 from rounding alone). On Kaggle: `training/kaggle/merge/` (set `RUN`).
- Upload to `<hf-user>/pocket-reasoner-0.6b-runB` (private until the owner says otherwise).

Do the same for the base model and Run A when you need them in the quantization table. Base goes through `merge_lora.py` without `--adapter` (Dec 16): Qwen's file stores the tied embedding twice (`lm_head` == `embed_tokens`), so a direct conversion made base's GGUF 296 MiB bigger than A's and B's; the re-save drops the copy and gives all three the same FP16 path.

## 2. GGUF with llama.cpp

```bash
# one-time build (laptop)
git clone https://github.com/ggml-org/llama.cpp
# CPU-only: Metal and Apple BLAS are on by default on macOS and can take work even with
# -ngl 0; phones run the plain ggml CPU path, so the laptop numbers must too (docs/09).
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF
cmake --build llama.cpp/build --config Release -j 8 --target llama-server llama-bench llama-quantize
# the converter pins transformers 4.57.x, so it gets its own venv (project venv has 5.x)
python3.12 -m venv .venv-llama
.venv-llama/bin/pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
.venv-llama/bin/pip install -e llama.cpp/gguf-py

# scripts/export_gguf.sh <merged_dir> <name>
python llama.cpp/convert_hf_to_gguf.py build/pr-0.6b-runB --outtype f16 \
  --outfile build/gguf/pr-0.6b-runB-f16.gguf
for q in Q8_0 Q4_K_M; do                      # Milestone 2: add Q6_K Q3_K_M Q2_K
  ./llama.cpp/build/bin/llama-quantize build/gguf/pr-0.6b-runB-f16.gguf \
    build/gguf/pr-0.6b-runB-$q.gguf $q
done
```

Check the current [llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) for exact paths and flags.

Record each file's size in MB in `results/quant/<model-name>/summary.json` (`notes` or a `file_size_mb` field).

## 3. Evaluate GGUF files

```bash
./llama.cpp/build/bin/llama-server -m build/gguf/pr-0.6b-runB-Q4_K_M.gguf \
  --port 8080 -c 2048 -t 4
python scripts/run_eval.py --backend openai --base-url http://localhost:8080/v1 \
  --model-name pr-0.6b-runB-Q4_K_M --tokenizer Qwen/Qwen3-0.6B \
  --dataset gsm8k --split test --subset test200 --concurrency 4 \
  --out results/quant/pr-0.6b-runB-Q4_K_M
```

- Evaluate base, Run A and Run B at FP16 (on Kaggle, `test200`), Q8_0 and Q4_K_M.
- If laptop CPU evals are too slow, build llama.cpp with CUDA on Kaggle (`-DGGML_CUDA=ON`) and run the same harness there.
- Sanity: Q8_0 completions should nearly match FP16 on the first 20 problems. If not, suspect the prompt/template, not quantization.

What to look for: Liu et al. report W8A8/W4A16 can be near-lossless and that RL-trained models degrade more at low bits. Our hypothesis is that Run B's shorter reasoning degrades less than Run A. Either result is reportable.

## 4. MLC build for WebLLM

Install MLC LLM per https://llm.mlc.ai/docs/install/mlc_llm.html (CPU build is enough here). As built, this runs on Kaggle in `training/kaggle/mlc/` (set `RUN`, CPU only): the macOS wheels fail code signing (docs/12). The laptop downloads the MLC folder and uploads it. The nightly wheel installs no `mlc_llm` command, so the script calls `python -m mlc_llm`.

```bash
# scripts/export_mlc.sh
mlc_llm convert_weight build/pr-0.6b-runB --quantization q4f16_1 \
  -o build/mlc/pocket-reasoner-0.6b-runB-q4f16_1-MLC
mlc_llm gen_config build/pr-0.6b-runB --quantization q4f16_1 \
  --conv-template qwen3 \
  --context-window-size 40960 --prefill-chunk-size 2048 \
  -o build/mlc/pocket-reasoner-0.6b-runB-q4f16_1-MLC
```

- **Reuse WebLLM's prebuilt model library.** Fine-tuning doesn't change the architecture, so the prebuilt Qwen3-0.6B q4f16_1 WebGPU library works with our weights ([MLC: convert weights](https://llm.mlc.ai/docs/compilation/convert_weights.html)). In the web app, take `model_lib` from the `Qwen3-0.6B-q4f16_1-MLC` entry in `webllm.prebuiltAppConfig.model_list`.
- The `context_window_size` and `prefill_chunk_size` in `mlc-chat-config.json` must match what that prebuilt library was compiled with. Read them from the prebuilt `mlc-ai/Qwen3-0.6B-q4f16_1-MLC` repo's `mlc-chat-config.json` and use the same values. (Read Dec 16 2026: `context_window_size` 40960, `prefill_chunk_size` 2048, conv template `qwen3`; the example above used to say 4096/1024.)
- Check the conversation template name against `mlc_llm gen_config --help` and the prebuilt repo's config; use whatever the prebuilt Qwen3 build uses.
- Compile your own library (`mlc_llm compile ... --device webgpu`, needs Emscripten) only if the prebuilt one refuses to load the weights.
- Upload the folder to `<hf-user>/pocket-reasoner-0.6b-runB-q4f16_1-MLC`. This repo must be **public** for the browser to fetch it; ask the owner first.

## 5. Uploads

| Repo | Contents | Visibility |
| --- | --- | --- |
| `...-0.6b-runA` | Merged FP16 Run A | Private |
| `...-0.6b-runB` | Merged FP16 Run B | Private until launch |
| `...-0.6b-runB-GGUF` | f16, Q8_0, Q4_K_M GGUF | Private until launch |
| `...-0.6b-runB-q4f16_1-MLC` | MLC weights + config + tokenizer | Public (needed by the demo) |

Each repo gets a short README: what it is, base model, training summary, link to the project repo.

## Acceptance

- The `merge_lora.py` check passes.
- GGUF Q8_0 and Q4_K_M load in `llama-server` and score within a sensible range of FP16 on `test200`.
- The MLC build loads in WebLLM on the laptop and answers a sample question with the expected `ANSWER:` line.
- Results recorded under `results/quant/` and tables regenerated.
