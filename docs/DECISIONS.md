# Changes to the original brief

## Data
- **IEEE-CIS only.** ULB has no card or user ID, so per-card velocity and historical-mean features cannot be built on it.
- **Fraud rate.** IEEE-CIS is about 3.5% fraud. The "below 0.2%" figure matches ULB (about 0.17%). Report the real number.
- **No true card ID.** Phase 2 builds a proxy from card and address fields. Treat it as an assumption and state it in the README.
- **The proxy ID is never a model feature.** Labels can spread across transactions of a reported account, so the model could memorise accounts. Use only aggregates over past rows.
- **Past rows only.** Velocity and historical mean exclude the current and any later transaction.
- **TransactionDT is an offset, not a clock time.** Hour of day is relative.

## Modelling
- **Calibrate probabilities** before any cost calculation.
- **Threshold depends on amount.** Blocking is cheaper than approving when p * amount > (1 - p) * fp_cost, so p > fp_cost / (fp_cost + amount). Compare this with a single tuned threshold.
- **Three decisions need three costs** (approve, review, block). Add an analyst review cost as a stated assumption.
- **Validation is used in time order:** earlier part for early stopping and calibration, later part for thresholds. Test is used once, at the end.

## Scope
- LightGBM, with XGBoost as the only comparison. No CatBoost.
- pandas, not polars.
- Optuna after a working baseline.
- Local MLflow tracking. No model registry unless something needs it.
- The API needs past transactions for velocity features. Start with a small in-memory history store and list it as a limitation.

## Phase 4 protocol
- Validation is cut in half by time. The early half drives early stopping, calibration and the single threshold. The late half is for reporting.
- The review policy assumes analysts are always right, so its savings are an upper bound.
