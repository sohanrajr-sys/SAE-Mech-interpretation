#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Stage 6: Generate Plots + Summary ==="
python -m src.analysis.visualize
python -m src.analysis.summarize
echo "=== Done. Figures → results/figures/  Summary → results/summary.json ==="
