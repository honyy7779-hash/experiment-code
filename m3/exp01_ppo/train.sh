#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
algo=${1:?use dqn or ppo}
root=${2:-runs}
case "$algo" in
  dqn) script=../../MultiDismantler/train.py ;;
  ppo) script=train_ppo.py ;;
  *) exit 2 ;;
esac
for seed in 2026 2027 2028; do
  for cost in unit degree; do
    out="$root/$algo/$seed"
    mkdir -p "$out"
    python -B "$script" --cost "$cost" --out "$out" --seed "$seed" --updates 2500 \
      --validate-every 500 --dim 32 --batch 768 --envs 500 --validation 512 \
      | tee -a "$out/$cost.log"
  done
done
