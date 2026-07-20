.PHONY: help setup test lint ingest train serve docker-build docker-up k8s-deploy clean

help:
	@echo "Production MLOps Platform Makefile"
	@echo "-----------------------------------"
	@echo "make setup        - Install dependencies"
	@echo "make test         - Run full unit & integration test suite"
	@echo "make lint         - Run Ruff code linter"
	@echo "make ingest       - Execute raw data ingestion & split"
	@echo "make train        - Execute Optuna HPO & model training"
	@echo "make serve        - Launch FastAPI prediction REST service"
	@echo "make docker-build - Build multi-stage Docker container"
	@echo "make docker-up    - Spin up full docker-compose cluster"
	@echo "make k8s-deploy   - Deploy manifests to Kubernetes cluster"
	@echo "make clean        - Remove bytecode, logs, and build caches"

setup:
	pip install -e .[dev]

test:
	python -m unittest discover -s tests/unit

lint:
	python -m ruff check src/ tests/

ingest:
	python main.py ingest

train:
	python main.py train --hpo

serve:
	uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t production-mlops-platform/serving:latest .

docker-up:
	docker-compose up --build

k8s-deploy:
	kubectl apply -f infrastructure/k8s/deployment.yaml
	kubectl apply -f infrastructure/k8s/service.yaml
	kubectl apply -f infrastructure/k8s/hpa.yaml

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov build dist *.egg-info
