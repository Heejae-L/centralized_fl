#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

ROUNDS="${ROUNDS:-700}"
LR="${LR:-0.1}"
DEVICE="${DEVICE:-auto}"
DATA_ROOT="${DATA_ROOT:-./data}"
RUN_NAME="paper_mnist_2nn_shard_$(date +%Y%m%d_%H%M%S)"

python3 main.py \
  --run-name "${RUN_NAME}" \
  --dataset mnist \
  --download \
  --data-root "${DATA_ROOT}" \
  --model mnist_2nn \
  --num-clients 100 \
  --partition shard \
  --num-shards 200 \
  --shards-per-client 2 \
  --client-fraction 0.1 \
  --local-epochs 1 \
  --batch-size 10 \
  --rounds "${ROUNDS}" \
  --lr "${LR}" \
  --target-acc 0.97 \
  --device "${DEVICE}" \
  --seed 0

echo
echo "Saved result: ${PROJECT_DIR}/results/${RUN_NAME}"
cat "${PROJECT_DIR}/results/${RUN_NAME}/summary.json"
