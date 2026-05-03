#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Stage 2: Collect 25M Residual Stream Activations ==="
echo "NOTE: This writes ~26GB to disk (results/activations/). Adjust"
echo "      activations.n_tokens in configs/config.yaml to reduce."
python -m src.activations.collect
echo "=== Done. Activations saved to results/activations/ ==="
