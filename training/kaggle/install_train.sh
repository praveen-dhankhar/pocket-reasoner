#!/usr/bin/env bash
# Training env on a Kaggle T4, mirroring Unsloth's official T4 install cell (Dec 2026).
# Pin exact versions here (and in VERSIONS.md) once the smoke run passes.
# Usage: bash install_train.sh <repo checkout>
set -euo pipefail

# Keep Kaggle's torch: upgrading it can pull a CUDA build the T4 driver can't load.
TORCH=$(python -c "import torch; print(torch.__version__.split('+')[0])")
TV=$(python -c "import torchvision; print(torchvision.__version__.split('+')[0])")
pip install -q "torch==$TORCH" "torchvision==$TV" bitsandbytes xformers unsloth triton
# torchao 0.18 needs torch >= 2.10; peft >= 0.19 needs torchao >= 0.16 (Unsloth's note).
TORCHAO=$(python -c "import torch; v=tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])); print('torchao>=0.16.0' if v >= (2, 10) else 'torchao>=0.16.0,<0.18.0')")
pip install -q --no-deps --upgrade "$TORCHAO"
pip install -q transformers==5.15.1 "datasets>=4.7.0,<5.0.0"
pip install -q --no-deps trl==1.13.0
pip install -q --no-deps --force-reinstall \
  "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" \
  "unsloth @ git+https://github.com/unslothai/unsloth"
# --no-deps: never let this package's unpinned deps move the stack above.
pip install -q --no-deps -e "$1"
