#!/usr/bin/env bash
# Run the full pipeline end-to-end.
# Each stage is idempotent — re-run any script independently if a stage fails.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/01_train_transformer.sh
bash scripts/02_collect_activations.sh
bash scripts/03_train_sae.sh
bash scripts/04_run_patching.sh
bash scripts/05_analyze_features.sh
bash scripts/06_generate_results.sh

echo ""
echo "Pipeline complete. Results in results/"
echo "  summary.json     — all key metrics"
echo "  figures/         — all plots"
