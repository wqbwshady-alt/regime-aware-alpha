#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="${PYTHON:-python3}"
fi
cd "$ROOT"
"$PY" src/01_data_loader.py
"$PY" src/02_features.py
"$PY" src/03_hmm_model.py
"$PY" src/04_backtest.py
"$PY" src/05_walkforward.py
cp results/nav_comparison.png results/full_vs_oos_nav.png
cp results/walkforward_nav_comparison.png results/wf_comparison_nav.png
echo "Pipeline complete."
