#!/usr/bin/env bash
set -euo pipefail

trading-lstm train --config configs/config.yaml --input "${1:-data/raw/sample_ohlcv.csv}"
