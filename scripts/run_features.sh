#!/usr/bin/env bash
set -euo pipefail

trading-lstm features \
  --config configs/config.yaml \
  --input "${1:-data/processed/ohlcv_processed.csv}" \
  --output "${2:-data/processed/features.csv}"

