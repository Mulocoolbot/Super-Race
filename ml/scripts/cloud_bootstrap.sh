#!/usr/bin/env bash
set -euo pipefail

# Lightweight bootstrap script for cloud-full training on Linux/Colab/Kaggle.
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_DIR="${RUN_DIR:-runs/sprint2_cloud}"
EXPORT_DIR="${EXPORT_DIR:-assets/models}"

"${PYTHON_BIN}" -m pip install --upgrade pip
"${PYTHON_BIN}" -m pip install -r ml/requirements.txt
"${PYTHON_BIN}" -m maturin develop --release --manifest-path crates/py-bridge/Cargo.toml

while true; do
  OUT=$("${PYTHON_BIN}" ml/scripts/train_local.py \
    --mode cloud-full \
    --chunk-steps 500000 \
    --max-wall-minutes 15.0 \
    --run-dir "${RUN_DIR}" \
    --export-dir "${EXPORT_DIR}")
  echo "${OUT}"
  if echo "${OUT}" | grep -q "STATUS: ALL_DONE"; then
    break
  fi
done
