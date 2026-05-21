#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

RUN_NAME="fedavg_check_$(date +%Y%m%d_%H%M%S)"

python3 main.py \
  --run-name "${RUN_NAME}" \
  --rounds 5 \
  --num-train 800 \
  --num-test 300 \
  --num-clients 4 \
  --client-fraction 1.0 \
  --local-epochs 2 \
  --batch-size 64 \
  --lr 0.1 \
  --partition iid \
  --seed 7

SUMMARY_PATH="${PROJECT_DIR}/results/${RUN_NAME}/summary.json"
METRICS_PATH="${PROJECT_DIR}/results/${RUN_NAME}/metrics.csv"

echo
echo "FedAvg check finished."
echo "Summary: ${SUMMARY_PATH}"
echo "Metrics: ${METRICS_PATH}"
cat "${SUMMARY_PATH}"

python3 -c '
import json
import sys

summary_path = sys.argv[1]
with open(summary_path) as f:
    summary = json.load(f)

acc = summary["final_test_acc"]
loss = summary["final_test_loss"]
print(f"\nCheck: final_test_acc={acc:.4f}, final_test_loss={loss:.4f}")
if acc < 0.90 or loss > 0.20:
    raise SystemExit("FedAvg sanity check failed.")
print("FedAvg sanity check passed.")
' "${SUMMARY_PATH}"
