# Cost-Sensitive Fraud Detection

Scores card transactions, chooses **approve, review or block** by expected dollar loss, and explains each score. Built on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) data (about 590,000 labelled transactions, about 3.5% fraud) with a strict time-based split.

**On the held-out test set, the model cuts simulated fraud cost by 61%** compared with no screening ($20,620 against $53,015 per 10,000 transactions, amount-aware policy).

## Architecture

```mermaid
flowchart LR
  A[Kaggle CSVs] --> B[Validate and split by time]
  B --> C[Past-only features]
  C --> D[LightGBM]
  D --> E[Isotonic calibration]
  E --> F[FastAPI: decision and reasons]
  D --> M[(MLflow)]
  C --> G[Evidently drift reports]
  E --> G
```

## Results

Assumed costs: a missed fraud loses the transaction amount, blocking a good transaction costs $15, and one analyst review costs $3.

### Held-out test set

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
<!-- results:end -->

- LightGBM loses $12,087 less per 10,000 transactions than the baseline (amount-aware). **This gap flatters LightGBM:** on test, 1.02% of legitimate transactions scored exactly 1.0 with Logistic Regression, so its recall at 1% FPR is zero.
- The review row assumes analysts are always right, and 16% of transactions is a heavy workload.

### Kaggle late submission

Predictions for Kaggle's unlabelled test file, which covers a later period. This was submitted after the competition closed and is not a leaderboard placing.

| Data | ROC-AUC |
|---|---|
| Late validation | 0.911 |
| Kaggle public | 0.907 |
| Kaggle private | 0.883 |

## Key design choices

- **Split by time**, so the model is never trained on the future.
- **History features use only earlier transactions** and never read labels.
- **Calibrated probabilities** before any cost calculation.
- **Threshold depends on amount:** block when `p > 15 / (15 + amount)`.

More in [docs/DECISIONS.md](docs/DECISIONS.md).

## Model checks

Run on late validation with `scripts/model_checks.py`.

| Check | Result |
|---|---|
| PR-AUC against fraud rate | 0.529 against 0.033 |
| Calibration, predicted and actual fraud rate | 3.16% and 3.27% |
| Largest single feature | V258, 10.1% of total gain |
| Weekly PR-AUC | 0.560, 0.529, 0.521 |
| Trained on shuffled labels | PR-AUC 0.041 |
| Train and validation PR-AUC | 0.972 and 0.529 (**overfitting**) |

## Drift monitoring

Evidently compares important features with the training window, and scores with late validation. A distance of 0.1 or more counts as drift.

| Window | Drifted features | Score drift | Review or block |
|---|---|---|---|
| Validation | 7 of 32 | 0.000 | 16.5% |
| Test | 11 of 32 | 0.039 | 17.2% |
| Perturbed (synthetic) | 14 of 32 | 0.133 | 39.2% |

The synthetic bad batch crosses the score threshold. The real test window does not, although several features have shifted.

## API

`POST /predict` returns the calibrated fraud probability, the decision, the thresholds used and the top three SHAP contributions. `GET /health` reports that the service is up.

**Latency:** p95 115 ms and p50 73 ms on a laptop (in process, no network). This misses the 50 ms target; SHAP explanations are a major cost.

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
make evaluate    # once only; refuses to run if docs/test_results.md exists
make serve       # http://127.0.0.1:8000/docs
```

Other commands:

```bash
make mlflow                              # compare runs in the browser
uv run python scripts/model_checks.py    # sanity checks
uv run python scripts/kaggle_submit.py   # needs test_transaction.csv and test_identity.csv
```

Docker (after `make model`):

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

## Project layout

```
configs/     settings and cost assumptions
notebooks/   leakage checks and error analysis
scripts/     model checks and Kaggle submission
src/         installable package: data, features, models, api, monitoring
tests/       unit and API tests
```

## Known limitations

- **LightGBM overfits.** Stronger regularisation is the next experiment.
- There is no real card ID. It is guessed from `card1`, `addr1` and `D1`.
- Card history features showed no clear benefit on validation.
- API history is held in memory: it starts empty, is lost on restart and works in one process only.
- Many columns are anonymised, so some reasons are hard to interpret.
- Reasons explain the raw model score, not the calibrated probability.
- Labels are treated as known immediately. Real chargebacks arrive weeks later.
- The Logistic Regression baseline did not converge.
- Early stopping and calibration share the same validation half.

The dataset is not included in this repository.
