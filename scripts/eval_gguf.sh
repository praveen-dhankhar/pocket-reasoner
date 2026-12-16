#!/usr/bin/env bash
# GGUF accuracy on test200 through llama-server on the laptop (docs/05, T15).
# Speed is not measured here, so it uses 8 threads and 4 parallel requests;
# scripts/bench_native.sh does the timed 4-thread runs (docs/09).
# Usage: scripts/eval_gguf.sh <gguf> <model-name> [llama.cpp dir]
#   e.g. scripts/eval_gguf.sh build/gguf/pr-0.6b-runB-Q4_K_M.gguf pr-0.6b-runB-Q4_K_M
set -euo pipefail
gguf=$1 name=$2 bin=${3:-llama.cpp}/build/bin logs=build/native/$2 port=8088
mkdir -p "$logs"  # server logs are not results: build/ is git-ignored
# -c is the total context: 4 slots x 2048 tokens each, enough for the prompt + 768 new tokens.
"$bin/llama-server" -m "$gguf" --port $port -c 8192 -np 4 -t 8 > "$logs/eval-server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
until curl -sf "localhost:$port/health" > /dev/null; do sleep 1; done
.venv/bin/python scripts/run_eval.py --backend openai --base-url "http://localhost:$port/v1" \
  --model-name "$name" --split test --subset test200 --concurrency 4 \
  --notes "llama.cpp CPU, 4 slots" --out "results/quant/$name"
