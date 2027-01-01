#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.12}
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Linux Python 3.12"'
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
python -m pip install "torch==2.9.1" --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
python -m pip install --only-binary=megatron-core -r requirements.txt
python -m pip check
python check_env.py --gpus 1
