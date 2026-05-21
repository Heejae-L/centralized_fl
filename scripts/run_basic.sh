#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

RUN_NAME="basic_$(date +%Y%m%d_%H%M%S)"

python3 main.py \
  --run-name "${RUN_NAME}" \
  --rounds 10 \
  --num-clients 10 \
  --client-fraction 1.0 \
  --local-epochs 1 \
  --batch-size 64 \
  --lr 0.05 \
  --partition iid \
  --seed 0

echo
echo "Saved result: ${PROJECT_DIR}/results/${RUN_NAME}"
cat "${PROJECT_DIR}/results/${RUN_NAME}/summary.json"
