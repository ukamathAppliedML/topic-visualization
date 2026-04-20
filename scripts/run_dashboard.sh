#!/usr/bin/env bash
# Quick launcher — activates venv and opens the Streamlit dashboard
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/.venv/bin/activate"
echo "Starting dashboard at http://localhost:8501 ..."
PYTHONPATH="$REPO_ROOT" streamlit run "$REPO_ROOT/app/dashboard.py" \
    --server.port 8501 \
    --server.headless false \
    --browser.gatherUsageStats false
