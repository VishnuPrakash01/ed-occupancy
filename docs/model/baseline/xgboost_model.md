# model/baseline/xgboost_model.py

## Purpose

Secondary baseline model: XGBoost regression predicting individual-patient
wait times (`TTC_minutes`, `TTT_minutes`, and their log-transforms) from the
processed patient-level dataset.

## Input

- `data/processed/processed_merged_dataset.csv`.

## Output

- Feature importance plots per target, saved to `plots/xgboost/`:
  `{target}_feature_importance.png`.
- Printed MAE/R² comparison table across all four targets.

## What it does

For each of `TTC_minutes`, `TTT_minutes`, `log_TTC_minutes`,
`log_TTT_minutes`:

1. Excludes all four target columns (and `DATE`/`date`) from the feature set
   — so predicting one target never leaks information from the others.
2. 80/20 random train/test split (`random_state=42`).
3. Trains an `XGBRegressor` (`n_estimators=200, max_depth=6,
   learning_rate=0.05, subsample=0.8, colsample_bytree=0.8`).
4. Reports MAE, R², and the top-10 feature importances.

## Key results (last real run)

| Target | MAE | R² |
|---|---|---|
| TTC_minutes | 111.11 | 0.191 |
| TTT_minutes | 18.70 | -0.573 |
| log_TTC_minutes | 1.17 | 0.143 |
| log_TTT_minutes | 0.81 | 0.314 |

`TTT_minutes`' negative R² means the raw (non-log) model performs *worse*
than predicting the mean — a real and important result, not a bug: `TTT_minutes` is
extremely right-skewed (max 215,051 minutes vs a median of ~6), and
log-transforming clearly helps (R² goes from -0.57 to 0.31).

Top features vary a lot by target: `hour`/`EdLocationName_base`/`time_bin`
dominate for TTC; `Over24`/`EdLocationName_base`/`HoursinEd` dominate for
TTT; `avg_unique_staff`/`day_of_week`/`daily_arrivals` dominate for
log_TTT — staffing-related features rank meaningfully (`avg_concurrent`
appears in the top 10 for 3 of the 4 targets), unlike in the occupancy model
(see `model/occupancy/xgboost_model.md`).

## Key decisions / caveats

- Reads `processed_merged_dataset.csv` **directly** (not via
  `from preprocessing import processed_df`, which was the original
  approach) — the cross-package import required `src/` on `sys.path`, was
  fragile depending on invocation style, and pulled in an unused
  `label_encoders` dict. Reading the saved CSV decouples this script from
  `src/` entirely.
- Random 80/20 split, not time-based — appropriate here since this is a
  per-patient regression, not a time series forecast (contrast with
  `model/occupancy/`).

## Depends on

`utils.py` (`save_plot`) via a bare import.
