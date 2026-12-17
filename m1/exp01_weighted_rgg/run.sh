#!/usr/bin/env bash
# Wall time includes tests, training, paired evaluation, auditing and reporting.
set -euo pipefail
cd "$(dirname "$0")"
run="${1:-runs/$(date +%Y%m%d_%H%M%S)}"
if [[ "${2:-}" != --timed ]]; then
    exec timeout --kill-after=5s 3590s bash "$0" "$run" --timed
fi
mkdir -p "$(dirname "$run")"
mkdir "$run"
start=$SECONDS
python -m pytest -q | tee "$run/tests.txt"
UPDATES="${UPDATES:-75000}" TRAIN_SECONDS=$((3150-SECONDS+start)) ./train_all.sh "$run"
python -u benchmark.py --run "$run" | tee "$run/benchmark.log"
python audit.py --run "$run"
python report.py --run "$run"
echo "$((SECONDS-start))" > "$run/elapsed_seconds.txt"
