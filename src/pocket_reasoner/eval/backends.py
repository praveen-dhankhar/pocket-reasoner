"""Backends turn rendered prompt strings into completions (docs/05).

They never apply a chat template: the harness renders prompts once with
prompt.render_prompt(), so every backend receives byte-identical input.
"""

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    finish_reason: str  # "stop" or "length" (truncated)
    latency_s: float


class OpenAIBackend:
    """Plain POST {base_url}/completions. Works with llama-server and vllm serve."""

    def __init__(self, base_url: str, model_name: str, concurrency: int = 1):
        self.url = base_url.rstrip("/") + "/completions"
        self.model_name = model_name
        self.concurrency = concurrency  # 1 when measuring latency, ~4 for accuracy only

    def _one(self, prompt: str, max_tokens: int) -> Generation:
        body = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,  # greedy (docs/05)
            # llama-server defaults to 1.1, which changes even greedy output;
            # 1.0 keeps it plain argmax like HF and vLLM.
            "repetition_penalty": 1.0,
            "stop": ["<|im_end|>"],
        }
        req = urllib.request.Request(
            self.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as resp:
            choice = json.load(resp)["choices"][0]
        return Generation(choice["text"], choice["finish_reason"], time.perf_counter() - t0)

    def generate(self, prompts: list[str], max_tokens: int) -> list[Generation]:
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(lambda p: self._one(p, max_tokens), prompts))


class HFBackend:
    """In-process transformers batched greedy generate. Slow but dependable."""

    def __init__(self, model_path: str, tokenizer, batch_size: int = 8, adapter_path: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # fp16 on GPU (T4 has no bf16); fp32 on CPU, where half-precision kernels are slow.
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        # A LoRA checkpoint is merged in memory so generation runs at full speed. The merge
        # happens in fp32, exactly like scripts/merge_lora.py: merging in fp16 rounds W + BA
        # twice and gave 47/50 identical answers vs the saved merge (Dec 16), not 50/50.
        load_dtype = torch.float32 if adapter_path else dtype
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=load_dtype)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path).merge_and_unload()
        self.model.to(device=self.device, dtype=dtype).eval()
        self.tok = tokenizer
        self.tok.padding_side = "left"  # decoder-only batching must pad on the left
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.pad_token_id}
        self.batch_size = batch_size

    def generate(self, prompts: list[str], max_tokens: int) -> list[Generation]:
        import torch

        out = []
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i : i + self.batch_size]
            # add_special_tokens=False: the rendered prompt already holds every special token.
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(self.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                ids = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            latency = (time.perf_counter() - t0) / len(batch)  # batch time, shared per problem
            for row in ids[:, enc["input_ids"].shape[1] :].tolist():
                stop = next((j for j, t in enumerate(row) if t in self.stop_ids), None)
                text = self.tok.decode(row[:stop], skip_special_tokens=True)
                out.append(Generation(text, "length" if stop is None else "stop", latency))
            print(f"  generated {len(out)}/{len(prompts)}", flush=True)
        return out
