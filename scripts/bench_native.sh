#!/usr/bin/env bash
# Laptop CPU benchmarks for one GGUF (docs/09): llama-bench speed, then time to answer and
# accuracy on the first 50 test200 problems via llama-server, with peak RAM from /usr/bin/time.
# Usage: scripts/bench_native.sh <gguf> <model-name> [llama.cpp dir]
#   e.g. scripts/bench_native.sh build/gguf/pr-0.6b-runB-Q4_K_M.gguf pr-0.6b-runB-Q4_K_M
set -euo pipefail
gguf=$1 name=$2 bin=${3:-llama.cpp}/build/bin out=results/native/$2 logs=build/native/$2 port=8089
threads=4  # phone-like core count for every model (docs/09)
mkdir -p "$out" "$logs"  # server logs are big and not results: build/ is git-ignored

# 1. Raw throughput: prefill on a 128-token prompt, decode of 256 tokens, 5 repetitions each.
"$bin/llama-bench" -m "$gguf" -t $threads -p 128 -n 256 -o json > "$out/bench.json"

# 2. Time to answer. One slot (-np 1) so the whole 2048 context serves the single request
# (auto slots would split it and could truncate 768-token answers); concurrency 1 to match.
# --cache-ram 0: no cross-request prompt cache (default 8 GiB), so peak RAM = model + KV + buffers.
/usr/bin/time -l "$bin/llama-server" -m "$gguf" --port $port -c 2048 -np 1 -t $threads --cache-ram 0 \
  > "$logs/server.log" 2> "$logs/server.err" &
timer=$!
trap 'kill $(pgrep -P $timer) 2>/dev/null || true' EXIT
until curl -sf "localhost:$port/health" > /dev/null; do sleep 1; done
.venv/bin/python scripts/run_eval.py --backend openai --base-url "http://localhost:$port/v1" \
  --model-name "$name" --split test --subset test200 --limit 50 --concurrency 1 \
  --notes "laptop CPU, llama.cpp -t $threads" --out "$out/answers50"
kill "$(pgrep -P $timer)"; wait $timer || true  # time prints rusage once the server exits
trap - EXIT

# 3. One summary.json for the on-device table.
.venv/bin/python - "$out" "$gguf" $threads "$logs" <<'EOF'
import json, re, sys
from pathlib import Path
out, gguf, threads, logs = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
bench = json.loads((out / "bench.json").read_text())
speed = lambda key: next(r["avg_ts"] for r in bench if r[key] > 0)
answers = json.loads((out / "answers50" / "summary.json").read_text())
rss = re.search(r"(\d+)\s+maximum resident set size", (logs / "server.err").read_text())
summary = {
    "model_name": answers["model_name"],
    "prefill_tok_s": round(speed("n_prompt"), 1),
    "decode_tok_s": round(speed("n_gen"), 1),
    "median_time_to_answer_s": answers["median_latency_s"],
    "mean_completion_tokens": answers["mean_completion_tokens"],
    "accuracy_50": answers["accuracy"],
    "peak_ram_mb": round(int(rss.group(1)) / 2**20) if rss else None,  # macOS reports bytes
    "threads": threads,
    "file_size_mb": round(gguf.stat().st_size / 2**20),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
EOF
