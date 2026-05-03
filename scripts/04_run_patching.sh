#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Stage 4: Activation Patching (300 experiments) ==="
python -m src.patching.activation_patch
echo "=== Done. Results saved to results/patching/ ==="
