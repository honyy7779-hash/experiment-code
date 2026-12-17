#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
while [[ ! -f results/E10/seconds ]] && (( $(date +%s) < $(cat results/E10/start)+1800 )); do sleep 2; done
for group in E00 E01 E11; do
    date -u
    echo "starting $group"
    ./group.sh "$group" || echo "$group failed, status $?"
    echo "finished $group"
    tail -n 9 "results/$group/log"
done
