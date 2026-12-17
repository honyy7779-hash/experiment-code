#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${1:-runs}
for seed in 2026 2027 2028; do
  for cost in degree unit; do
    out="$root/f_only/$seed"
    mkdir -p "$out"
    python -B train.py --cost "$cost" --seed "$seed" --out "$out" | tee -a "$out/$cost.log"
  done
done
