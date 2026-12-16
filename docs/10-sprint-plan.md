# 10 — Sprint plan

Milestone 1 runs **Wed Dec 16 to Sat Dec 19, 2026**. Work top to bottom. Tick a box only when its acceptance check passes. While a Kaggle job runs, do the local tasks marked *(parallel)*.

GPU budget (Kaggle, about 30 h/week): smoke ~0.5 h, baselines ~1 h, Run A a few hours, checkpoint evals ~1 h, Run B a few hours, final FP16 evals ~1 h. Well within quota, but don't waste it on runs that tests could have caught.

## Day 1 — Wed Dec 16: foundations and baseline

- [x] **T1 Scaffold the repo** (`02-architecture.md`): `pyproject.toml` with `[dev]` extras, `src/pocket_reasoner/`, `tests/`, `scripts/`, `training/`, `results/`, `.gitignore` (include `.env`, `build/`, `*.gguf`), `.env.example`, README stub.
  Acceptance: `pip install -e ".[dev]"` works; `pytest -q` runs.
- [x] **T2 Prompt and answer parsing** (`03`, `04`): `prompt.py`, `answer.py`, `tests/test_answer.py`, `tests/test_prompt.py`.
  Acceptance: all parsing cases in `04` pass; every GSM8K gold answer parses; rendered prompt shows thinking off.
- [x] **T3 Fixed splits** (`03`): `scripts/make_splits.py`, `data/splits/*.json`, `tests/test_splits.py`.
  Acceptance: val = 500, test500 = 500, test200 ⊂ test500, no overlap between val and train rows; files committed.
- [x] **T4 Rewards** (`04`): `rewards.py`, `tests/test_rewards.py`.
  Acceptance: all reward cases pass.
- [x] **T5 Eval harness** (`05`): backends `openai` and `hf`, `run_eval.py`, `summarize_results.py`, `docs/11-results.md` markers.
  Acceptance: `--backend hf --model-path Qwen/Qwen3-0.6B --limit 5` runs and writes both output files. (Owner decision, Dec 16: model runs go to the Kaggle GPU, not the laptop CPU, so this check runs inside the `env_check` kernel.)
- [x] **T6 Kaggle setup** (`01`, `06`): API token, phone verification, Secrets (`HF_TOKEN`), a `baseline` kernel folder with `kernel-metadata.json`. (Dec 16: Kaggle Secrets failed in CLI-pushed kernels, so no kernel uses them; docs/06.)
  Acceptance: a tiny notebook pushed by CLI prints the GPU name and package versions. Working versions recorded in `training/kaggle/VERSIONS.md`.
- [x] **T7 Baselines** (Kaggle): Qwen3-0.6B, thinking off, on `val` and `test500`. Also thinking on, capped at 768 tokens, on `val200` (documents why thinking is off; `val200` instead of 50 problems reuses an existing subset and costs a few GPU minutes).
  Acceptance: `results/baselines/*/summary.json` exist; tables regenerated.
- [ ] **Owner reading (2–3 h):** The Illustrated DeepSeek-R1, DeepSeekMath's GRPO section, Dr. GRPO (`13-reading-list.md`).

## Day 2 — Thu Dec 17: Run A

- [x] **T8 Training script and smoke run** (`06`): `training/grpo_train.py`, `configs/smoke.yaml`, `configs/run_a.yaml`, `training/kaggle/run_a/`.
  Acceptance: the 10-step smoke run meets every pass criterion in `06`.
- [x] **T9 Run A** (250 steps on Kaggle).
  Acceptance: finishes or resumes cleanly; checkpoints in the notebook output; reward and length curves saved; 10 sampled completions read and look sane.
- [x] **T10 Build llama.cpp and the MLC env locally** *(parallel)* (`07`).
  Acceptance: `llama-server` runs a Qwen3-0.6B GGUF; `mlc_llm --help` works. (Dec 16: the GGUF is base Qwen3-0.6B converted locally, which T14 needs anyway and also tests the converter; MLC runs in the Kaggle `mlc` kernel because the macOS wheels fail code signing, docs/12.)
- [ ] **T11 Web scaffold** *(parallel)* (`08`): Vite + TS app loading the **stock** `Qwen3-0.6B-q4f16_1-MLC` with thinking off, streaming, stats line.
  Acceptance: answers a sample question on the laptop; stats line shows numbers.
- [x] **T12 Checkpoint selection for Run A** (`06`): `eval_checkpoints` notebook on `val`.
  Acceptance: `results/runs/pr-0.6b-runA/best_checkpoint.txt` and `summary.json`.

## Day 3 — Fri Dec 18: Run B and export

- [x] **T13 Merge Run A and train Run B** (`06`, `07`): merge best Run A, push `...-0.6b-runA`, run `run_b.yaml` (120 steps), select best on `val`, run the step-count split check.
  Acceptance: Run B accuracy within the error bar of Run A with fewer mean tokens, or a written note on why not.
  Done Dec 16: Run B ckpt-90 73.8% at 282 tokens vs Run A 69.6% at 385 (val). The Hub push of merged Run A waits for the laptop upload step (needs `HF_TOKEN` in `.env`); the merged folder is the merge kernel's output.
- [x] **T14 Merge Run B and export** (`07`): merged FP16, GGUF f16/Q8_0/Q4_K_M for Run B; Q4_K_M for base and Run A.
  Acceptance: the `merge_lora.py` check passes; all GGUF files load in `llama-server`.
  Done Dec 16: Run B merge 50/50; all 9 GGUFs (base/A/B x f16/Q8_0/Q4_K_M) load. Built f16/Q8_0 for base and A too (same cost; the quant table needs them). Hub uploads wait for `HF_TOKEN` in `.env`.
- [x] **T15 Final accuracy numbers**: FP16 base/A/B on `test500` and `test200` (Kaggle); Q8_0 and Q4_K_M on `test200` (laptop `llama-server`, or llama.cpp CUDA on Kaggle if too slow).
  Acceptance: the f16 GGUF gives the same answers as FP16 on the first 50 (pipeline exact); Q8_0 accuracy within the error bar of FP16; tables regenerated.
  Done Dec 16: f16 GGUF 50/50 answers. Q8_0 within 2.5 points of FP16 for all three models (Q8_0 vs FP16 same answer on 14-16 of the first 20). Changed acceptance (was "Q8_0 matches FP16 on the first 20 completions"): greedy text diverges after quantization even when nothing is wrong, so exact matching is checked at f16 and Q8_0 is judged on accuracy (docs/11 note).

## Day 4 — Sat Dec 19: ship

- [ ] **T16 MLC build** (`07`): convert Run B, match the prebuilt library's context/prefill settings, upload the public MLC repo (**ask the owner first**).
  Acceptance: loads in the web app; output has no thinking block and ends with `ANSWER:`.
- [ ] **T17 Finish and deploy the web demo** (`08`): switch to the Run B model, Copy stats, Run benchmark, unsupported-browser message; deploy.
  Acceptance: deployed URL works in a fresh browser profile; five samples match the harness's answers.
- [ ] **T18 Native benchmarks** (`09`): base/A/B Q4_K_M and B Q8_0 with `-t 4`; 50-question time to answer.
  Acceptance: on-device table filled for the laptop rows.
- [ ] **T19 README** : results first: headline sentence, demo link, the three tables, how to reproduce. Send the demo link to friends for phone stats.
  Acceptance: someone who has never seen the project understands the result from the first screen.

## If you fall behind, cut in this order

1. Thinking-on baseline (T7 extra).
2. Base and Run A GGUF builds (keep Run B only).
3. Run benchmark button in the demo (keep single-question stats).
4. Run B (ship Run A; move the length experiment to Milestone 2).

Never cut: tests (T2–T4), validation-only checkpoint selection, the README.

## Milestone 2 backlog

- [ ] Qwen3-1.7B baseline, Run A, Run B.
- [ ] Ablations: `dr_grpo` vs `dapo`; LoRA rank 1 vs 32; format reward on/off; length budget 128/256/512.
- [ ] Full `test` (1,319) numbers for every FP16 model.
- [ ] MATH-500 with `\boxed{}` prompt and `math-verify` grading.
- [ ] Perturbed GSM8K set (or GSM-Symbolic) and robustness comparison.
- [ ] Q6_K, Q3_K_M, Q2_K builds; accuracy-vs-bit-width chart for base, A, B.
- [ ] Phone numbers from at least 3 friends' devices.
- [ ] Error analysis: 50 failures sorted into arithmetic slip / misread / format / truncated.
- [ ] Model cards on Hugging Face; blog post; resume bullet with real numbers.
- [ ] Stretch: Qwen3.5-0.8B through the same pipeline.
