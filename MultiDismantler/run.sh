#!/usr/bin/env bash
# Run in the project root. The optional second argument is an upstream checkout.
set -euo pipefail
run="${1:-runs/$(date +%Y%m%d_%H%M%S)}"
ref="${2:-}"
mkdir -p "$(dirname "$run")"
mkdir "$run"
start=$SECONDS
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu \
    --format=csv,nounits -l 3 > "$run/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python -u train.py --out "$run" --minutes "${MINUTES:-40}" --updates "${UPDATES:-100000}" \
    --dim "${DIM:-32}" --batch "${BATCH:-768}" --seed "${SEED:-2026}" | tee "$run/train.log"
kill "$monitor" 2>/dev/null || true
wait "$monitor" || true
trap - EXIT
extra=()
if [[ -n "$ref" ]]; then
    extra=(--reference "$ref" --policies compact hda reference)
fi
python parameters.py "$run"/{unit,degree}/{best,last}.pt | tee "$run/PARAMETERS.md"
python -u evaluate.py --run "$run" "${extra[@]}" | tee "$run/evaluate.log"
python report.py --run "$run"
echo "Completed in $((SECONDS-start)) seconds. See $run/REPORT.md" | tee "$run/elapsed.txt"
