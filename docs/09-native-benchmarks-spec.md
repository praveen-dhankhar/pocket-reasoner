# 09 — Native benchmarks spec (llama.cpp on the laptop)

Measure on-device speed and memory with llama.cpp on the laptop CPU. llama.cpp's CPU path is the same runtime phones use, so the laptop gives a fair comparison between models and precisions (Run A vs Run B, Q8_0 vs Q4_K_M). Label these as **laptop numbers**, not phone numbers.

## Setup

- llama.cpp built in the export env (`07-export-spec.md`).
- Close other heavy apps; plug in the laptop and turn **Low Power Mode off** (`pmset -g | grep lowpowermode` must say 0): it throttles the CPU.
- llama.cpp is built CPU-only (`-DGGML_METAL=OFF -DGGML_BLAS=OFF`, docs/07 §2) so no run touches the laptop GPU.
- Use **4 threads** (`-t 4`) for every run so the laptop isn't using every core of a much bigger machine than a phone. Record the CPU model and OS in `results/native/machine.json`.

## 1. Raw throughput: `llama-bench`

```bash
./llama.cpp/build/bin/llama-bench -m build/gguf/pr-0.6b-runB-Q4_K_M.gguf \
  -t 4 -p 128 -n 256 -o json > results/native/pr-0.6b-runB-Q4_K_M/bench.json
```

- `-p 128`: prompt processing (prefill) speed with a 128-token prompt (our prompts are short).
- `-n 256`: generation (decode) speed for 256 tokens.
- Check `llama-bench --help` for current flags and output formats.
- Run for: base Q4_K_M, Run A Q4_K_M, Run B Q4_K_M, Run B Q8_0.

## 2. Real answers: time to answer

Decode speed alone hides the point of Run B: fewer tokens per answer. Measure end-to-end time on real questions.

```bash
./llama.cpp/build/bin/llama-server -m build/gguf/pr-0.6b-runB-Q4_K_M.gguf \
  --port 8080 -c 2048 -t 4
python scripts/run_eval.py --backend openai --base-url http://localhost:8080/v1 \
  --model-name pr-0.6b-runB-Q4_K_M --tokenizer Qwen/Qwen3-0.6B \
  --dataset gsm8k --split test --subset test200 --limit 50 --concurrency 1 \
  --out results/native/pr-0.6b-runB-Q4_K_M
```

- Concurrency 1, so latency is per question, not shared.
- Report the **median** `latency_s` and accuracy on these 50.
- Same 50 problems for every model.

## 3. Peak memory

- Linux: while `llama-server` runs a question, read `VmHWM` from `/proc/<pid>/status`.
- macOS / Windows: use Activity Monitor / Task Manager peak memory, or `/usr/bin/time -l` (macOS) around `llama-cli` with one question.
- llama.cpp also prints model and KV-cache buffer sizes at load; record those too.

`scripts/bench_native.sh <gguf> <name>` should run steps 1–2 and write `summary.json` with: `prefill_tok_s`, `decode_tok_s`, `median_time_to_answer_s`, `accuracy_50`, `peak_ram_mb` (filled manually if needed), `threads`, `file_size_mb`.

## 4. Optional: a borrowed Android phone

If a friend lends an Android phone for an afternoon:

1. Install Termux (from F-Droid), then `pkg install git cmake clang`.
2. Clone and build llama.cpp on the phone with CMake ([llama.cpp Android docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md)).
3. Copy the GGUF to the phone and run the same `llama-bench` command (try `-t 4`).
4. Optionally run `llama-server` on the phone and point the harness at it over Wi-Fi for time-to-answer.

## Results

`summarize_results.py` builds the on-device table in `11-results.md` from `results/native/**/summary.json` and `results/web/*.jsonl`.

## Acceptance

- All four GGUF builds benchmarked with identical settings.
- Run B vs Run A time-to-answer comparison is in the table, with accuracy on the same 50 problems.
- Machine details recorded.
