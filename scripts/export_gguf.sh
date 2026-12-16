#!/usr/bin/env bash
# Merged HF folder -> GGUF f16, Q8_0, Q4_K_M (docs/07 §2). Needs a built llama.cpp checkout.
# Usage: scripts/export_gguf.sh <merged_or_hf_dir> <model-name> [llama.cpp dir]
#   e.g. scripts/export_gguf.sh build/pr-0.6b-runB pr-0.6b-runB
set -euo pipefail
src=$1 name=$2 lcpp=${3:-llama.cpp} out=build/gguf
mkdir -p "$out"
# f16 first: every quant is made from the same full-precision GGUF.
"${PY:-.venv-llama/bin/python}" "$lcpp/convert_hf_to_gguf.py" "$src" --outtype f16 --outfile "$out/$name-f16.gguf"
for q in Q8_0 Q4_K_M; do  # Milestone 2: add Q6_K Q3_K_M Q2_K
  "$lcpp/build/bin/llama-quantize" "$out/$name-f16.gguf" "$out/$name-$q.gguf" "$q"
done
ls -l "$out/$name"-*.gguf  # sizes go into the quant summary.json notes (docs/07)
