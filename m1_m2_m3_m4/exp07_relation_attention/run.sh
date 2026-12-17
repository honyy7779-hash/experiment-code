#!/usr/bin/env bash
# Standard PPO. Reuse complete jobs. Refuse to overwrite a partial training run.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=runs/main
if [[ -f "$root/sha256.json" ]]; then
    python -u test_relation.py
    python -u verify.py
    exit 0
fi
prev=../exp06_node_attention/runs/main
mkdir -p "$root/extended"
for part in '' extended/; do
    if [[ ! -d "$root/${part}N0" ]]; then
        cp -r "$prev/${part}N0" "$root/${part}N0"
    fi
done
train_missing() {
    local out=$1 updates=$2 seed group
    shift 2
    for seed in 2026 2027 2028; do
        local waiting=()
        for group in "$@"; do
            if [[ ! -f "$out/$group/$seed/last.pt" ]]; then
                waiting+=("$group")
            fi
        done
        if (( ${#waiting[@]} )); then
            python -u train_relation.py --out "$out" --updates "$updates" --seeds "$seed" --groups "${waiting[@]}"
        fi
    done
}
python -u test_relation.py | tee runs/tests.log
train_missing "$root" 2500 R1 S1 R0 R0.1 R0.2 S2 SM R2 R3.1 R3 R0h R1h R2h
python -u select_budget.py | tee runs/selection.log
read -r -a nominees <<< "$(python -c 'import json; d=json.load(open("runs/main/selection.json")); print(*d["nominees"] if d["extend"] else [])')"
if (( ${#nominees[@]} )); then
    train_missing "$root/extended" 5000 "${nominees[@]}" | tee -a runs/extended.log
fi
if [[ ! -f "$root/scores.csv" ]]; then
    python -u benchmark_relation.py | tee runs/benchmark.log
fi
if (( ${#nominees[@]} )) && [[ ! -f "$root/extended/scores.csv" ]]; then
    python -u benchmark_relation.py "$root/extended" --groups N0 "${nominees[@]}" | tee runs/benchmark_extended.log
fi
python -u analyze.py | tee runs/analysis.log
python -u diagnostics.py | tee runs/diagnostics.log
python -u diagnostics.py --timing
python -u null_probe.py | tee runs/null_probe.log
if [[ ! -f "$root/sensitivity.csv" ]]; then python -u sensitivity.py | tee runs/sensitivity.log; fi
python -u oracle_relation.py | tee runs/oracle.log
python -u summarize.py | tee runs/summary.log
python -u verify.py | tee runs/verify.log
