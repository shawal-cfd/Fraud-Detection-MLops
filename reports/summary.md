# Drift summary

Features: 32 important or watched ones, against the training window.
Scores: against late validation.

| Window | Drifted features | Score drift | Mean score | Review or block |
|---|---|---|---|---|
| validation | 7 of 32 | 0.000 | 0.0317 | 16.5% |
| test | 11 of 32 | 0.039 | 0.0360 | 17.2% |
| perturbed | 14 of 32 | 0.133 | 0.0463 | 39.2% |

## Most shifted features

- **validation:** id_31, id_30, DeviceInfo, D15, D1, D10, D4
- **test:** V294, id_31, id_30, DeviceInfo, D15, V156, D10, hour_cos
- **perturbed:** TransactionAmt, amount_to_past_mean, V294, id_31, ProductCD, id_30, DeviceInfo, D15
