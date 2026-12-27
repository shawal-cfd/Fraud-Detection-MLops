.PHONY: setup download ingest features test lint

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
