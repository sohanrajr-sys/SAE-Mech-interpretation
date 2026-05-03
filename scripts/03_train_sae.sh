#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Stage 3: Train Sparse Autoencoders (one per layer) ==="
python -m src.sae.train
echo "=== Done. SAE checkpoints saved to results/sae/ ==="
