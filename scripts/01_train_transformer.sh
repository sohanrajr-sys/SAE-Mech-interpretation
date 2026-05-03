#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Stage 1: Train 2-layer Transformer on WikiText-103 ==="
python -m src.transformer.train
echo "=== Done. Model saved to results/transformer/model.pt ==="
