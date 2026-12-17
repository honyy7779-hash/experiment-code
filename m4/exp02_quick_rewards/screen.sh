#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,nounits -l 2 > gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for mode in pair layer pooled audc; do
  start=$(date +%s)
  timeout -k 2s 600s python -u run.py "$mode"
  echo "$mode $(( $(date +%s)-start ))" >> timing.txt
done
