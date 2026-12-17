#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p runs/main
if [[ -f runs/main/sha256.json ]]; then
    python -u test_mechanism.py
    python -u verify.py
    exit 0
fi
python -u test_mechanism.py | tee runs/test.log
if [[ ! -e runs/main/association.csv ]]; then
    python -u structure.py | tee runs/structure.log
fi
for seed in 2026 2027 2028; do
    missing=()
    for group in A B C D E F G Q BQ CQ UnitLocal Local; do
        if [[ ! -e runs/main/$group/$seed/last.pt ]]; then
            missing+=("$group")
        fi
    done
    if (( ${#missing[@]} )); then
        python -u train_coverage.py --groups "${missing[@]}" --seeds "$seed" | tee -a runs/train.log
    fi
done
if [[ ! -e runs/main/scores.csv ]]; then
    python -u benchmark_coverage.py | tee runs/benchmark.log
fi
python -u analyze.py | tee runs/analysis.log
python -u probe.py | tee runs/probe.log
python -u verify.py | tee runs/verify.log
