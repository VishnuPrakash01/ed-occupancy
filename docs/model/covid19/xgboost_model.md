# model/covid19/xgboost_model.py

## Purpose

Same architecture as `model/occupancy/xgboost_model.py`, but trained only on
pre-pandemic data and tested on 2020 — measuring how much a model trained
before COVID-19 degrades once the pandemic actually hits.

## Input

- `data/processed/processed_hourly_occupancy.csv`.
- Shared feature engineering from `model/covid19/_data.py` (its own copy of
  the same logic as `model/occupancy/_data.py` — deliberately duplicated
  rather than imported across folders, so each pipeline-stage folder stays
  standalone with no cross-directory imports).

## Outputs

- `plots/covid19/xgboost/`: `actual_vs_predicted_30d.png`,
  `actual_vs_predicted_full_year.png` (the full test year, to show exactly
  where the model diverges once COVID hits — this plot doesn't exist in the
  `model/occupancy/` version), `scatter_actual_vs_predicted.png`,
  `feature_importance.png`.
- `data/models/covid19_predictions_2020_xgboost.csv`.

## What it does

Identical to `model/occupancy/xgboost_model.py`'s XGBoost training/
evaluation logic, but with the split changed to **train 2014–2018, val
2019, test 2020**.

## Key results (last real run)

| Split | MAE | RMSE | R² |
|---|---|---|---|
| Train | 3.301 | 4.201 | 0.9334 |
| Val | 3.851 | 4.876 | 0.9248 |
| Test | 5.164 | 6.703 | 0.8872 |

18 features (down from 22, same removal as `model/occupancy/`). Test
performance is noticeably worse than the equivalent `model/occupancy/` test
split on 2024 (MAE 5.164 vs 4.345, R² 0.8872 vs 0.9201) — consistent with
2020 being a genuine distribution shift the pre-pandemic-trained model
wasn't prepared for. Top features: `lag_1h` (0.594), `arrivals` (0.124),
`hour_of_day` (0.078), `lag_24h` (0.063), `lag_2h` (0.042), `lag_168h`
(0.019), `lag_4h` (0.018), `roll_mean_24h` (0.017), `roll_mean_4h` (0.011),
`admission_load_ratio` (0.008) — broadly similar ranking to the occupancy
model, though slightly less lag_1h-dominated.

## Key decisions / caveats

- No `EXCLUDE_MISMATCHES` handling here (unlike `model/occupancy/`) — not
  needed since this script was written after that toggle was already
  understood to be a no-op for hourly data.
- Doesn't persist a `.joblib` model (unlike `model/occupancy/xgboost_model.py`)
  — nothing currently needs to reload the COVID-19 model outside this
  script.

## Depends on

`model/covid19/_data.py`, `utils.py`.
