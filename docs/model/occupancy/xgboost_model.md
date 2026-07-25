# model/occupancy/xgboost_model.py

**The primary model** (approved Meeting 5).

## Purpose

Predicts ED occupancy (`patients_present`) one hour ahead, using XGBoost, on
a genuine time-based split.

## Input

- `data/processed/processed_hourly_occupancy.csv`.
- Shared feature engineering from `model/occupancy/_data.py`.

## Outputs

- `plots/occupancy/xgboost/`: `actual_vs_predicted_30d.png`,
  `scatter_actual_vs_predicted.png`, `feature_importance.png`,
  `occupancy_by_hour_of_day.png`.
- `data/models/occupancy_predictions_2024_xgboost_{run_label}.csv` —
  per-hour actual/predicted/error for the test year.
- `data/models/occupancy_xgboost_model.joblib` — the fitted model,
  persisted so other scripts (currently `staffing_need.py`) can reload it
  without retraining.
- `data/models/occupancy_xgboost_model_meta.json` — `feature_cols` (exact
  training column order), `predict_hours_ahead`, `ed_capacity`, `test_years`.

## What it does

1. `_data.py`'s `load_hourly()` engineers lag features (1, 2, 4, 8, 24, 168h
   — justified by the autocorrelation plot in `eda_occupancy.py`), rolling
   mean (4h, 24h) and rolling std (24h) of `patients_present`, and builds the
   target as `patients_present` shifted -1h.
2. `_data.py`'s `time_split()` splits by year: **train 2014–2022, val 2023,
   test 2024** — a genuine forward-in-time holdout, not a random split.
3. Trains `XGBRegressor` (`n_estimators=500, max_depth=6,
   learning_rate=0.05, early_stopping_rounds=20, eval_metric="mae"`) with
   the validation set used for early stopping.
4. Evaluates MAE/RMSE/R² on train/val/test, plots actual-vs-predicted (first
   30 days and full scatter), feature importance, and mean occupancy by hour
   of day.
5. Persists the model + metadata (see Outputs).

## Key results (last real run)

| Split | MAE | RMSE | R² |
|---|---|---|---|
| Train | 3.602 | 4.586 | 0.9503 |
| Val | 3.967 | 5.049 | 0.9098 |
| Test | 4.345 | 5.499 | 0.9201 |

18 features (down from 22 — `admitted_count`, `ed_only_patients`,
`admission_rate`, `available_capacity` have been removed from `features.py`).
Top features: `lag_1h` (0.584 importance — by far the dominant predictor),
`lag_24h` (0.189), `lag_2h` (0.056), `arrivals` (0.055), `lag_168h` (0.037),
`lag_4h` (0.023), `hour_of_day` (0.020), `roll_mean_24h` (0.017),
`roll_mean_4h` (0.007), `admission_load_ratio` (0.004). **`avg_concurrent`
(staffing) does not appear in the top 10** — see `staffing_need.md` for the
direct consequence of this.

## Key decisions / caveats

- `EXCLUDE_MISMATCHES` (an env var main.py sets) is read and printed but is
  a **no-op** here — `time_bin_mismatch` only exists in the patient-level
  `processed_merged_dataset.csv`, not in the hourly occupancy file.
- The R² values (0.91–0.95) look very strong, but that's largely because
  `lag_1h` alone explains most of the variance (occupancy one hour ago is a
  very good predictor of occupancy now) — this is a genuine nowcast/short-
  horizon result, not evidence that the model understands demand drivers
  deeply.
- These numbers are after `admitted_count`, `ed_only_patients`,
  `admission_rate`, and `available_capacity` were removed from
  `features.py` (18-feature set, down from 22). As expected, `lag_1h`
  absorbed a larger share of importance than before (0.584 vs. the previous
  22-feature run's 0.553), and test R² dropped slightly (0.9201 vs. 0.944)
  since those removed columns had captured some real signal.

## Depends on

`model/occupancy/_data.py` (`load_hourly`, `time_split`, `evaluate`),
`utils.py` (`save_plot`).

## Feeds into

`model/occupancy/staffing_need.py` (loads the persisted `.joblib` model and
`_meta.json`).

