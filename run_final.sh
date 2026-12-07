#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:-models/butterfly-tinystories-12m}"
RUN_NAME="${2:-final}"

python train_shrike_lm.py prepare --work-dir "$WORK_DIR"

nice -n 10 python train_shrike_lm.py train \
  --work-dir "$WORK_DIR" \
  --run-name "$RUN_NAME" \
  --resume auto \
  --max-steps 25000 \
  --warmup-steps 500 \
  --qat-steps 1500 \
  --micro-batch 32 \
  --grad-accum 8 \
  --eval-batch 32 \
  --desktop-yield-ms 15
