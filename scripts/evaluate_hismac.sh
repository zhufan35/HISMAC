#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: scripts/evaluate_hismac.sh CHECKPOINT [DATA]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python evaluation/evaluate.py \
  --config configs/main_experiment.yaml \
  --checkpoint "$1" \
  ${2:+--data "$2"} \
  --split test
