.PHONY: setup download ingest features train model mlflow serve benchmark drift evaluate test lint

setup:
	uv sync

download:
	uv run python -m fraud_detection.data.download

ingest:
	uv run python -m fraud_detection.data.ingest

test:
	uv run pytest

lint:
	uv run ruff check .

features:
	uv run python -m fraud_detection.features.run

train:
	uv run python -m fraud_detection.models.train

mlflow:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

model:
	uv run python -m fraud_detection.models.costed --model lightgbm

serve:
	uv run uvicorn fraud_detection.api.main:app --port 8000

benchmark:
	uv run python -m fraud_detection.api.benchmark

drift:
	uv run python -m fraud_detection.monitoring.drift

evaluate:
	uv run python -m fraud_detection.models.evaluate_test
