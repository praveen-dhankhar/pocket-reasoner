import * as webllm from "@mlc-ai/web-llm";
import { SYSTEM_PROMPT } from "./prompt";
import { SAMPLES } from "./samples";

// Run B, quantized by MLC (docs/07 §4), run by the PREBUILT Qwen3-0.6B WebGPU library:
// fine-tuning changed weights, not the architecture (docs/08 "Model registration").
const MODEL_ID = "pocket-reasoner-0.6b-runB-q4f16_1-MLC";
// Where the weights live: the Hub repo for the deployed site (web/.env.production), or a
// local copy for testing before upload (web/README.md). WebLLM wants an absolute URL.
const MODEL_URL = import.meta.env.VITE_MODEL_URL;
const base = webllm.prebuiltAppConfig.model_list.find((m) => m.model_id === "Qwen3-0.6B-q4f16_1-MLC")!;
const appConfig: webllm.AppConfig = {
  model_list: [
    {
      model: new URL(MODEL_URL ?? ".", location.href).href,
      model_id: MODEL_ID,
      model_lib: base.model_lib,
      required_features: ["shader-f16"],
    },
  ],
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $("status");
const question = $<HTMLTextAreaElement>("question");
const ask = $<HTMLButtonElement>("ask");
const bench = $<HTMLButtonElement>("bench");
const copy = $<HTMLButtonElement>("copy");
const output = $("output");
const stats = $("stats");

for (const s of SAMPLES) {
  const b = document.createElement("button");
  b.textContent = `Sample #${s.id}`;
  b.onclick = () => (question.value = s.question);
  $("samples").append(b);
}

async function main(): Promise<void> {
  if (!MODEL_URL) {
    status.textContent = "Build error: VITE_MODEL_URL is not set (see web/README.md).";
    return;
  }
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter || !adapter.features.has("shader-f16")) {
    status.textContent =
      "This browser can't run the model: it needs WebGPU with 16-bit shaders. " +
      "Try recent Chrome or Edge on a desktop, or Safari on iOS 26+.";
    return;
  }

  const engine = await webllm.CreateWebWorkerMLCEngine(
    new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }),
    MODEL_ID,
    { appConfig, initProgressCallback: (p) => (status.textContent = p.text) },
  );
  status.textContent = "Model ready. Later visits load it from the browser cache.";
  const gpu = adapter.info ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture } : null;
  let lastRun: object[] = [];

  // One greedy answer, streamed into the page; returns the stats line docs/08 asks for.
  async function solve(text: string, questionId: number | null) {
    output.textContent = "";
    const t0 = performance.now();
    let firstTokenMs = 0;
    let usage: webllm.CompletionUsage | undefined;
    const chunks = await engine.chat.completions.create({
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: text.trim() },
      ],
      temperature: 0, // greedy, same as the eval harness
      repetition_penalty: 1.0, // plain argmax, same as the harness
      max_tokens: 768,
      stream: true,
      stream_options: { include_usage: true },
      // Prefills "<think>\n\n</think>\n\n": the same prompt the HF template
      // renders with enable_thinking=False, which training and eval use.
      extra_body: { enable_thinking: false },
    });
    for await (const chunk of chunks) {
      const delta = chunk.choices[0]?.delta.content || "";
      if (delta && !firstTokenMs) firstTokenMs = performance.now() - t0;
      output.textContent += delta;
      if (chunk.usage) usage = chunk.usage;
    }
    const stat = {
      device: navigator.userAgent,
      gpu,
      model: MODEL_ID,
      question_id: questionId,
      ttft_ms: Math.round(firstTokenMs),
      tok_s: +(usage?.extra?.decode_tokens_per_s ?? 0).toFixed(1),
      total_ms: Math.round(performance.now() - t0),
      completion_tokens: usage?.completion_tokens ?? 0,
    };
    stats.textContent =
      `First token ${stat.ttft_ms} ms · decode ${stat.tok_s} tok/s · ` +
      `total ${(stat.total_ms / 1000).toFixed(1)} s · ${stat.completion_tokens} tokens`;
    return stat;
  }

  const buttons = [ask, bench];
  const busy = (on: boolean) => buttons.forEach((b) => (b.disabled = on));
  busy(false);

  ask.onclick = async () => {
    busy(true);
    const sample = SAMPLES.find((s) => s.question === question.value);
    lastRun = [await solve(question.value, sample?.id ?? null)];
    copy.disabled = false;
    busy(false);
  };

  // The five samples back to back: the number friends send back from their phones.
  bench.onclick = async () => {
    busy(true);
    lastRun = [];
    for (const s of SAMPLES) {
      question.value = s.question;
      lastRun.push(await solve(s.question, s.id));
    }
    const median = (xs: number[]) => xs.sort((a, b) => a - b)[Math.floor(xs.length / 2)];
    const runs = lastRun as { total_ms: number; tok_s: number }[];
    stats.textContent =
      `Benchmark, ${runs.length} questions: median time to answer ` +
      `${(median(runs.map((r) => r.total_ms)) / 1000).toFixed(1)} s · median decode ` +
      `${median(runs.map((r) => r.tok_s)).toFixed(1)} tok/s. Press Copy stats and send it back.`;
    copy.disabled = false;
    busy(false);
  };

  // One JSON line per answer; the owner appends them to results/web/phone_stats.jsonl.
  copy.onclick = async () => {
    await navigator.clipboard.writeText(lastRun.map((r) => JSON.stringify(r)).join("\n"));
    copy.textContent = "Copied";
    setTimeout(() => (copy.textContent = "Copy stats"), 1500);
  };
}

main().catch((e) => (status.textContent = `Error: ${e}`));
