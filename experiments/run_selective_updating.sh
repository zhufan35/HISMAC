#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python experiments/run_selective_updates.py \
  --config configs/selective_updating.yaml "$@"
