#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for seed in 456 7 2032 1701 101; do
  python training/train.py \
    --config configs/main_experiment.yaml \
    --seed "$seed" \
    --output-dir "runs/main/seed_${seed}"
done
