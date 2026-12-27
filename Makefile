.PHONY: setup download ingest features train model mlflow test lint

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
