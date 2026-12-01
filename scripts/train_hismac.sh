#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python training/train.py \
  --config configs/main_experiment.yaml \
  --seed "${1:-456}" \
  --output-dir "runs/main/seed_${1:-456}"
