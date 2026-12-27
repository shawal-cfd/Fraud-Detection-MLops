# Cost-sensitive fraud detection

Status: Phase 1 (scaffolding and data ingestion).

## Run
1. `make setup`
2. Write `time_based_split` in `src/fraud_detection/data/split.py`, then `make test`
3. Accept the IEEE-CIS rules on Kaggle and set up your API token
4. `make download`
5. `make ingest`

Run commands from the project root. Design choices are in `docs/DECISIONS.md`.

After the first `make setup`, commit `uv.lock` so CI and your machine use the same versions.
