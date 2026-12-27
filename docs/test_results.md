# Test results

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
