#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in E00|E10|E01|E11|original) ;; *) exit 2;; esac
dir="results/$1"
mkdir -p results
mkdir "$dir"
date +%s > "$dir/start"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 5 > "$dir/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
timeout --kill-after=3s 1795s bash -euc '
if [[ "$1" != original ]]; then python -u fit.py "$1" "$2"; fi
python -u score.py "$1" "$2"
' bash "$1" "$dir" > "$dir/log" 2>&1
echo "$(($(date +%s)-$(cat "$dir/start")))" > "$dir/seconds"
