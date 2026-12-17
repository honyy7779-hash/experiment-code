#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for group in binary_S binary_J electric_J electric_S binary_F electric_F electric_S75 electric_S25; do
    python -u run.py "$group" --out "${1:-.}"
done
