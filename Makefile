.PHONY: setup data preprocess run dashboard notebook test clean help

help:
	@echo "BERTopic HR Compliance — available targets:"
	@echo "  make setup       — create virtualenv and install all deps"
	@echo "  make data        — generate synthetic HR communications dataset"
	@echo "  make preprocess  — clean and chunk raw data"
	@echo "  make run         — fit BERTopic (all 3 modes)"
	@echo "  make pipeline    — data + preprocess + run in sequence"
	@echo "  make dashboard   — launch Streamlit dashboard"
	@echo "  make notebook    — launch JupyterLab"
	@echo "  make test        — run pytest suite"
	@echo "  make clean       — remove generated data and model caches"

setup:
	bash scripts/setup.sh

data:
	.venv/bin/python src/data_gen.py

preprocess:
	.venv/bin/python src/preprocess.py

run:
	.venv/bin/python src/topic_model.py

pipeline: data preprocess run

dashboard:
	.venv/bin/streamlit run app/dashboard.py \
		--server.port 8501 \
		--browser.gatherUsageStats false

notebook:
	.venv/bin/jupyter lab notebooks/

test:
	.venv/bin/pytest tests/ -v --tb=short

clean:
	rm -rf data/raw/ data/processed/ .pytest_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
