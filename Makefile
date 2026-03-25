.PHONY: help install setup data train api dashboard test lint docker-up docker-down clean

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# —— Setup ————————————————————————————————————————————
install: ## Install production dependencies
	pip install -r requirements.txt
	python -m spacy download en_core_web_trf

install-dev: ## Install development dependencies
	pip install -r requirements-dev.txt
	python -m spacy download en_core_web_trf

setup: install-dev ## Full setup (deps + data + models)
	cp -n .env.example .env || true
	python scripts/download_data.py
	python scripts/download_models.py

# —— Data —————————————————————————————————————————————
data: ## Download and preprocess dataset
	python scripts/download_data.py

# —— Training —————————————————————————————————————————
train-topics: ## Train LDA topic model
	python scripts/train_topics.py

fine-tune: ## Fine-tune sentiment model (requires GPU)
	python src/models/fine_tune.py

evaluate: ## Generate performance report
	python scripts/evaluate.py

# —— Services —————————————————————————————————————————
api: ## Run FastAPI server locally
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard: ## Run Streamlit dashboard locally
	streamlit run src/dashboard/app.py --server.port 8501

# —— Testing ——————————————————————————————————————————
test: ## Run all tests
	pytest tests/ -v --tb=short

test-unit: ## Run unit tests only
	pytest tests/unit/ -v

test-integration: ## Run integration tests only
	pytest tests/integration/ -v

test-cov: ## Run tests with coverage report
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

# —— Code Quality —————————————————————————————————————
lint: ## Run linters (ruff + mypy)
	ruff check src/ tests/
	ruff format --check src/ tests/
	mypy src/ --ignore-missing-imports

format: ## Auto-format code
	ruff check --fix src/ tests/
	ruff format src/ tests/

# —— Docker ———————————————————————————————————————————
docker-up: ## Start all services with Docker Compose
	docker compose up --build -d

docker-down: ## Stop all services
	docker compose down

docker-logs: ## Tail logs from all services
	docker compose logs -f

# —— Cleanup ——————————————————————————————————————————
clean: ## Remove generated files
	rm -rf data/raw/ data/processed/ data/results/
	rm -rf models/sentiment/ models/ner/ models/topics/
	rm -rf .pytest_cache/ htmlcov/ .mypy_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
