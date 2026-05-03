#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Stage 5: Feature Analysis + Robustness Evaluation ==="
python -m src.analysis.feature_analysis
python -m src.robustness.eval
echo "=== Done. Results saved to results/analysis/ and results/robustness/ ==="
