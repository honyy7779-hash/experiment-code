#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run="${1:-runs/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$run"
end=$((SECONDS+${TRAIN_SECONDS:-3150}))
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu --format=csv,nounits -l 5 > "$run/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
remaining=2
for kind in er ba; do
    seconds=$(((end-SECONDS)/remaining))
    ((seconds>0)) || exit 124
    minutes=$(awk -v s="$seconds" 'BEGIN {print s/60}')
    python -u train.py --kind "$kind" --out "$run/$kind" --updates "${UPDATES:-75000}" --minutes "$minutes" | tee "$run/$kind.log"
    remaining=$((remaining-1))
done
