# 08 — Web demo spec (WebLLM)

A static web page that downloads the Run B MLC build once, then answers GSM8K-style questions fully offline in the browser with WebGPU. It also collects speed numbers from any device, including friends' phones.

Read the [WebLLM paper](https://arxiv.org/abs/2412.15803) and the [WebLLM SDK docs](https://llm.mlc.ai/docs/deploy/webllm.html). Check the current `@mlc-ai/web-llm` README before coding; APIs change.

## Stack

- Vite + TypeScript, no UI framework (plain DOM is enough).
- `@mlc-ai/web-llm`, engine in a Web Worker so the page stays responsive.
- Deploy: Vercel or GitHub Pages (static build output).

## Model registration

```ts
import * as webllm from "@mlc-ai/web-llm";

const base = webllm.prebuiltAppConfig.model_list.find(
  (m) => m.model_id === "Qwen3-0.6B-q4f16_1-MLC",
)!;

const MODEL_ID = "pocket-reasoner-0.6b-runB-q4f16_1-MLC";

const appConfig: webllm.AppConfig = {
  model_list: [{
    model: "https://huggingface.co/<hf-user>/pocket-reasoner-0.6b-runB-q4f16_1-MLC",
    model_id: MODEL_ID,
    model_lib: base.model_lib,          // reuse the prebuilt Qwen3-0.6B WebGPU library
    required_features: ["shader-f16"],
  }],
};
```

Optionally add the stock `Qwen3-0.6B-q4f16_1-MLC` as a second selectable model for a "base vs tuned" comparison (it downloads separately; off by default).

## Engine in a worker

```ts
// worker.ts
import { WebWorkerMLCEngineHandler } from "@mlc-ai/web-llm";
const handler = new WebWorkerMLCEngineHandler();
self.onmessage = (msg) => handler.onmessage(msg);

// main.ts
const engine = await webllm.CreateWebWorkerMLCEngine(
  new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }),
  MODEL_ID,
  { appConfig, initProgressCallback: (p) => setStatus(p.text) },
);
```

## Generation

- Messages: exactly the system prompt from `web/src/prompt.ts` (mirror of `prompt.py`) plus the user question.
- `temperature: 0`, `max_tokens: 768`, streaming with `stream_options: { include_usage: true }` (usage arrives on the last chunk).
- **Thinking must be off**, matching training. Check how the installed WebLLM version controls Qwen3 thinking (look for `enable_thinking` in `extra_body` or the conversation template). Verify on a sample: the output must contain no `<think>` reasoning. If it can't be turned off, tell the owner before shipping; the numbers would not match the eval.

```ts
const t0 = performance.now();
let firstTokenMs = 0, reply = "", usage: any = null;
const chunks = await engine.chat.completions.create({
  messages, temperature: 0, max_tokens: 768, stream: true,
  stream_options: { include_usage: true },
});
for await (const chunk of chunks) {
  const delta = chunk.choices[0]?.delta.content || "";
  if (delta && !firstTokenMs) firstTokenMs = performance.now() - t0;
  reply += delta;
  if (chunk.usage) usage = chunk.usage;
}
const totalMs = performance.now() - t0;
```

## Page features (Milestone 1)

1. **Load panel:** model size, a progress bar during the first download, and a note that later visits load from the browser cache.
2. **Question box** with five sample GSM8K questions from `samples.ts` (taken from `test`, not train).
3. **Answer view:** streamed reasoning (collapsible "show reasoning"), the final `ANSWER:` value highlighted.
4. **Stats line under each answer:** time to first token, decode tokens/s, total time, completion tokens.
5. **"Copy stats" button:** copies one line of JSON: `{device: navigator.userAgent, gpu: <adapter info if available>, model, ttft_ms, tok_s, total_ms, completion_tokens, question_id}`. Friends paste this back; the owner saves the lines into `results/web/phone_stats.jsonl`.
6. **Run benchmark button:** runs the five sample questions back to back and shows median time to answer and tokens/s, then offers "Copy stats" for the whole run.
7. **Unsupported fallback:** if `navigator.gpu` is missing or `shader-f16` is unavailable, show a clear message (and, Milestone 2, offer a q4f32_1 build).
8. **About section:** one paragraph on the project, links to the repo and Hugging Face model.

Keep styling minimal and mobile-friendly. Don't polish UI before the results tables are filled.

## Deploy

- `npm run build` → static `dist/`.
- Vercel: import the repo, root `web/`, framework Vite. Or GitHub Pages via an Action.
- The MLC repo on Hugging Face must be public for the page to fetch weights.

## Collecting phone numbers

- Send the link to 3–5 friends with different phones. iPhones need iOS 26+ for WebGPU in Safari; some older models may not support it. Recent Chrome on many Android phones supports WebGPU.
- Ask each to press **Run benchmark**, then **Copy stats**, and send the text back.
- Add each line to `results/web/phone_stats.jsonl`; `summarize_results.py` adds them to the on-device table.

## Acceptance

- Loads and answers on the laptop in Chrome; stats line shows sensible numbers.
- Output has no thinking block and ends with an `ANSWER:` line.
- Accuracy spot check: the five samples match the eval harness's answers for the same model (small differences are possible between runtimes; investigate if more than one differs).
- Deployed URL works in a fresh browser profile.
- `tests/test_prompt.py` confirms `prompt.ts` matches `prompt.py`.
