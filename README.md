# Cost-sensitive fraud detection

Scores card transactions, decides approve, review or block by expected dollar loss, and explains each score. Built on the IEEE-CIS Fraud Detection dataset with a time-based split.

```mermaid
flowchart LR
  A[Kaggle CSVs] --> B[Validate and split by time]
  B --> C[Past-only features]
  C --> D[LightGBM]
  D --> E[Calibration]
  E --> F[FastAPI: decision and reasons]
  D --> M[(MLflow)]
  C --> G[Evidently drift reports]
  E --> G
```

## Results

A missed fraud costs the transaction amount, blocking a good one $15, and a review $3 (assumed).

<!-- results:start -->
| Test set | Logistic Regression | LightGBM |
|---|---|---|
| PR-AUC | 0.189 | 0.537 |
| Recall at 1% FPR | 0.000 | 0.449 |
| Cost per 10k, no fraud system | $53,015 | $53,015 |
| Cost per 10k, threshold 0.5 | $43,403 | $40,860 |
| Cost per 10k, single tuned threshold | $39,232 | $25,943 |
| Cost per 10k, amount-aware | $32,707 | $20,620 |
| Cost per 10k, with review | $18,358 | $10,264 |
| Share sent to review | 42.8% | 16.0% |

**On the test set, LightGBM saves $12,087 per 10,000 transactions compared with the Logistic Regression baseline (amount-aware policy).**

The review row assumes analysts are always right.
<!-- results:end -->

On late validation, amount-aware LightGBM lost $19,864 per 10,000 transactions, against $26,267 for Logistic Regression and $49,778 with no fraud system.

API latency: see [docs/latency.md](docs/latency.md). Drift: see [reports/summary.md](reports/summary.md).

## Reproduce

Needs Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/), make, and a Kaggle account that has accepted the competition rules. Run from the project root.

```bash
make setup
make test
make download
make ingest
make features
make model
uv run python -m fraud_detection.models.costed --model logreg
make benchmark
make drift
make evaluate
make serve      # http://127.0.0.1:8000/docs
```

Docker, after `make model`: `docker build -t fraud-api .` then `docker run -p 8000:8000 fraud-api`.

## Known limitations

- There is no real card ID. It is guessed from `card1`, `addr1` and `D1`.
- The card history features showed no clear benefit on validation.
- The API keeps history in memory: it starts empty, is lost on restart and works in one process only.
- Many columns are anonymised, so some reasons are hard to interpret.
- Reasons explain the raw model score, not the calibrated probability.
- The review policy assumes perfect analysts.
- Labels are treated as known immediately. Real chargebacks arrive weeks later.
- The Logistic Regression baseline did not converge, so it may be slightly weaker than it could be.
- Probability calibration and early stopping share the same validation half.

Design choices: [docs/DECISIONS.md](docs/DECISIONS.md). The dataset is not included in this repository.
