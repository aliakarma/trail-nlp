.PHONY: install install-dev lint typecheck test test-unit test-integration \
        test-regression test-gpu reproduce docs docs-serve clean \
        download-data format check

# ── Setup ─────────────────────────────────────────────────────────────────
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pre-commit install
	nbstripout --install --attributes .gitattributes

# ── Code Quality ──────────────────────────────────────────────────────────
lint:
	ruff check trail/ tests/ scripts/
	ruff format --check trail/ tests/ scripts/

format:
	ruff check --fix trail/ tests/ scripts/
	ruff format trail/ tests/ scripts/

typecheck:
	mypy trail/ --ignore-missing-imports

check: lint typecheck

# ── Tests ─────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --cov=trail --cov-report=term-missing \
	       --cov-report=xml:coverage.xml -m "not gpu and not slow"

test-unit:
	pytest tests/unit/ -v --cov=trail --cov-report=term-missing -m "not gpu"

test-integration:
	pytest tests/integration/ -v --timeout=300 -m "not gpu"

test-regression:
	pytest tests/regression/ -v

test-gpu:
	pytest tests/ -v -m "gpu" --timeout=600

test-all:
	pytest tests/ -v --cov=trail --cov-report=term-missing

# ── Data ──────────────────────────────────────────────────────────────────
download-data:
	python scripts/download_data.py --all

download-data-test:
	python scripts/download_data.py --dataset sst2 paws_x

# ── Reproduction ──────────────────────────────────────────────────────────
reproduce:
	bash scripts/reproduce_paper.sh

reproduce-quick:
	# Single seed, XLM-R only — for smoke-testing (~2 hours)
	python scripts/train.py --config-name trail_xlmr_saraiki seed=42
	python scripts/evaluate.py --run trail_xlmr_saraiki_seed42 --split test

# ── Documentation ─────────────────────────────────────────────────────────
docs:
	mkdocs build

docs-serve:
	mkdocs serve --dev-addr 0.0.0.0:8000

# ── Cleanup ───────────────────────────────────────────────────────────────
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache htmlcov dist build coverage.xml
	rm -rf outputs/checkpoints/* outputs/logs/* outputs/results/*

clean-data:
	rm -rf data/raw/* data/processed/*
