#!/usr/bin/env bash
# Merged HF folder -> MLC q4f16_1 weights + mlc-chat-config.json for WebLLM (docs/07 §4).
# Reuses WebLLM's prebuilt Qwen3-0.6B q4f16_1 WebGPU library, so these settings must match
# mlc-ai/Qwen3-0.6B-q4f16_1-MLC's mlc-chat-config.json (read Dec 16 2026: 40960 / 2048 / qwen3).
# Usage: scripts/export_mlc.sh <merged_dir> <out_dir>
#   e.g. scripts/export_mlc.sh build/pr-0.6b-runB build/mlc/pocket-reasoner-0.6b-runB-q4f16_1-MLC
set -euo pipefail
# `python -m mlc_llm`: the nightly wheel (0.26.dev6) installs no `mlc_llm` console script (MLC docs fallback).
src=$1 out=$2
python -m mlc_llm convert_weight "$src" --quantization q4f16_1 --output "$out"
python -m mlc_llm gen_config "$src" --quantization q4f16_1 --conv-template qwen3 \
  --context-window-size 40960 --prefill-chunk-size 2048 --output "$out"
