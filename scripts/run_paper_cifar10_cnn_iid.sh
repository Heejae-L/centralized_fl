#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

ROUNDS="${ROUNDS:-2000}"
LR="${LR:-0.15}"
DEVICE="${DEVICE:-auto}"
DATA_ROOT="${DATA_ROOT:-./data}"
RUN_NAME="paper_cifar10_cnn_iid_$(date +%Y%m%d_%H%M%S)"

python3 main.py \
  --run-name "${RUN_NAME}" \
  --dataset cifar10 \
  --download \
  --data-root "${DATA_ROOT}" \
  --model cifar10_cnn \
  --num-clients 100 \
  --partition iid \
  --client-fraction 0.1 \
  --local-epochs 5 \
  --batch-size 50 \
  --rounds "${ROUNDS}" \
  --lr "${LR}" \
  --lr-decay 0.99 \
  --target-acc 0.85 \
  --device "${DEVICE}" \
  --seed 0

echo
echo "Saved result: ${PROJECT_DIR}/results/${RUN_NAME}"
cat "${PROJECT_DIR}/results/${RUN_NAME}/summary.json"
