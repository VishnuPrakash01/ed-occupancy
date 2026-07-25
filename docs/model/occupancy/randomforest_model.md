# model/occupancy/randomforest_model.py

## Purpose

Random Forest counterpart to `xgboost_model.py` — same t+1h occupancy
target, same time-based split, for comparison.

## Input

- `data/processed/processed_hourly_occupancy.csv`.
- Shared feature engineering from `model/occupancy/_data.py` (identical to
  the XGBoost script — same lags, same rolling features, same split years).

## Outputs

- `plots/occupancy/randomforest/`: same four plot types as the XGBoost
  script.
- `data/models/occupancy_predictions_2024_randomforest_{run_label}.csv`.
- `data/models/occupancy_randomforest_model.joblib` +
  `occupancy_randomforest_model_meta.json` (persisted, same pattern as the
  XGBoost script, though nothing currently reloads the RF version).

## What it does

Same data pipeline as `xgboost_model.py` (via the shared `_data.py`), but
trains a `RandomForestRegressor` (`n_estimators=300, max_depth=12,
min_samples_split=5, min_samples_leaf=2, n_jobs=-1`) — no early stopping
(not applicable to Random Forest), otherwise same evaluation and plotting.

## Key results (last real run)

| Split | MAE | RMSE | R² |
|---|---|---|---|
| Train | 3.069 | 3.904 | 0.9640 |
| Val | 4.036 | 5.133 | 0.9068 |
| Test | 4.408 | 5.577 | 0.9178 |

18 features (down from 22, same removal as the XGBoost version). Slightly
worse than XGBoost on test (higher MAE/RMSE, lower R²: 0.9178 vs 0.9201).
`lag_1h` dominates even more here (0.867 importance vs XGBoost's 0.584) —
Random Forest is putting almost all its weight on the single most recent
occupancy reading, with `arrivals` (0.091) a distant second and everything
else under 0.02.

## Key decisions / caveats

Same caveats as the XGBoost model apply (nowcast-driven R², 18-feature set
after the `features.py` trolley-sweep removal — `admitted_count`,
`ed_only_patients`, `admission_rate`, `available_capacity` are gone).
The fact that both algorithms independently converge on `lag_1h` as the
dominant feature — and neither ranks staffing highly — is a useful
agreement-across-models signal, even without a formal Rashomon-set analysis.

## Depends on

`model/occupancy/_data.py`, `utils.py`.
