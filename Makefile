# Every stage runs through `python -m src.cli <stage>` so the pipeline is testable and
# diffable. Stages are stubs until their feature lands (see PROJECT_LOG.md Feature Log).

UV := uv run
CLI := $(UV) python -m src.cli

.PHONY: setup lint format test data panel backtest benchmarks metrics robustness figures report \
        notebook all clean explorer

setup:
	uv sync

lint:
	$(UV) ruff check .
	$(UV) ruff format --check .

format:
	$(UV) ruff format .
	$(UV) ruff check --fix .

test:
	$(UV) pytest

# Network: re-pulls from yfinance and rewrites data/ snapshot + manifest. Never run in CI.
data:
	$(CLI) data

panel:
	$(CLI) panel

backtest:
	$(CLI) backtest

benchmarks:
	$(CLI) benchmarks

metrics:
	$(CLI) metrics

robustness:
	$(CLI) robustness

figures:
	$(CLI) figures

report:
	$(CLI) report

notebook:
	$(UV) jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.record_timing=False notebooks/strategy.ipynb

all: panel backtest benchmarks metrics robustness figures report

# The window explorer's data (scripts/export_explorer_data.py), rebuilt after `make all`
# into the explorer page given as EXPLORER_HTML; data.json is written beside the page.
explorer:
	@test -n "$(EXPLORER_HTML)" || { echo "usage: make explorer EXPLORER_HTML=<path to the explorer page>"; exit 2; }
	$(UV) python scripts/export_explorer_data.py --html $(EXPLORER_HTML)

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
