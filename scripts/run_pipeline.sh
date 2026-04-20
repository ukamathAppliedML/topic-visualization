#!/usr/bin/env bash
# Runs the full pipeline: datagen -> preprocess -> fit all 3 BERTopic modes
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/.venv/bin/activate"

echo "=== Step 1: Generate data ==="
PYTHONPATH="$REPO_ROOT" python "$REPO_ROOT/src/data_gen.py"

echo "=== Step 2: Preprocess ==="
PYTHONPATH="$REPO_ROOT" python "$REPO_ROOT/src/preprocess.py"

echo "=== Step 3: Fit all BERTopic modes ==="
FORCE=${1:-""}
if [ "$FORCE" = "--force" ]; then
    PYTHONPATH="$REPO_ROOT" python "$REPO_ROOT/src/topic_model.py" --force
else
    PYTHONPATH="$REPO_ROOT" python "$REPO_ROOT/src/topic_model.py"
fi

echo ""
echo "Pipeline complete. Run the dashboard:"
echo "  bash scripts/run_dashboard.sh"
