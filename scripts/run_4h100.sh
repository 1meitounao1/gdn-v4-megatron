#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
OUT_DIR="${OUT_DIR:-results/run-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT_DIR"
python check_env.py --gpus 4 --require-h100
torchrun --standalone --nproc_per_node=4 train.py --seq-length 8192 --global-batch-size 32 --micro-batch-size 1 --output "$OUT_DIR/8k.json"
torchrun --standalone --nproc_per_node=4 train.py --seq-length 32768 --global-batch-size 32 --micro-batch-size 1 --output "$OUT_DIR/32k.json"
python report.py "$OUT_DIR/8k.json" "$OUT_DIR/32k.json" --out "$OUT_DIR"
