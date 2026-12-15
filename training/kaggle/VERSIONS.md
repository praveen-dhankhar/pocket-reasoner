# Kaggle versions that worked

Libraries change fast (CLAUDE.md rule 4). Record what actually ran, so a later break can be diffed against it.

## Eval env: Kaggle image as shipped (env_check, Dec 16 2026, commit d50ab71)

- GPU: 2 x Tesla T4, 15360 MiB, driver 580.178.04 (`machine_shape: NvidiaTeslaT4`)
- python 3.13.16
- torch 2.11.0+cu130 (CUDA 13.0)
- transformers 5.20.2
- datasets 4.8.5
- `run_eval.py --backend hf --limit 5` on val: wrote predictions.jsonl + summary.json (accuracy 0.4, 1/5 truncated at 768)

## Training env: `install_train.sh` (smoke run)

To fill from the smoke kernel's `versions.txt`.
