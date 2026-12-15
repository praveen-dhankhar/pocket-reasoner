# Pocket Reasoner

Train Qwen3-0.6B with GRPO to solve grade-school math (GSM8K) with short, checkable reasoning, quantize it to 4-bit, and run it fully offline: llama.cpp on a laptop CPU and WebLLM in the browser.

**Question:** can RL make a small model both more accurate and more concise, and does that gain survive 4-bit quantization?

Results, demo link and reproduction steps land here at the end of the sprint. Specs live in [`docs/`](docs/).

## Dev setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```
