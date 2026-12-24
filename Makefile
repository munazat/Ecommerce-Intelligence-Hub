# Common tasks. Every target is a thin wrapper over `uv run`, so the commands also work
# without make (copy the recipe line).

.PHONY: help install lint format test check data models reports dashboard-data pipeline transfer \
        api dashboard brief docker-build docker-up

help:  ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install:  ## Install everything, including training extras and dev tools
	uv sync --all-extras --dev
	uv run pre-commit install

lint:  ## Ruff lint and format check
	uv run ruff check .
	uv run ruff format --check .

format:  ## Apply ruff fixes and formatting
	uv run ruff check --fix .
	uv run ruff format .

test:  ## Run the test suite
	uv run pytest

check: lint test  ## Lint and test

data:  ## Download the dataset and build bronze, silver, gold and snapshots
	uv run python -m hub.ingestion.download
	uv run python -m hub.ingestion.bronze
	uv run python -m hub.ingestion.silver
	uv run python -m hub.ingestion.gold
	uv run python -m hub.features.snapshots

models:  ## Analyse, segment, train, evaluate and score (about 10 minutes)
	uv run python -m hub.analytics.report
	uv run python -m hub.analytics.segment_report
	uv run python -m hub.models.train
	uv run python -m hub.models.recommend
	uv run python -m hub.models.forecast_report

transfer:  ## Run the client path on a second real retailer (CDNOW) and check it against what happened
	uv run python -m hub.evaluation.transfer

reports:  ## Decision report, drift report and PDF briefs from the current artifacts
	uv run python -m hub.decision.report
	uv run python -m hub.monitoring.report
	uv run python -m hub.reporting.build reference
	uv run python -m hub.reporting.build client --orders data/sample/shopify_orders_sample.csv --name "Sample Shopify store"

dashboard-data:  ## Rebuild the compact aggregates the dashboard reads
	uv run python -m hub.dashboard.artifacts

pipeline: data models reports dashboard-data  ## Everything, from download to dashboard

api:  ## Serve the scoring API on :8000
	HUB_ALLOW_OPEN=1 uv run uvicorn hub.api.main:app --reload --port 8000

dashboard:  ## Serve the dashboard on :8501
	uv run streamlit run app/streamlit_app.py

NAME ?= Your store
OUTPUT ?= reports/client_brief.pdf
brief:  ## PDF brief for an order export: make brief ORDERS=orders.csv NAME="Store"
	uv run python -m hub.reporting.build client --orders "$(ORDERS)" --name "$(NAME)" --output "$(OUTPUT)"

docker-build:  ## Build the serving image
	docker build -t intelligence-hub:latest .

docker-up:  ## Run API and dashboard with docker compose
	docker compose up --build
