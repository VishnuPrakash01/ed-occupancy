# model/baseline/randomforest_model.py

## Purpose

Random Forest counterpart to `xgboost_model.py` — same four targets, same
data, same split, for comparison.

## Input

- `data/processed/processed_merged_dataset.csv`.

## Output

- Feature importance plots per target, saved to `plots/randomforest/`.
- Printed MAE/R² comparison table.

## What it does

Identical structure to `model/baseline/xgboost_model.py` (same exclude-cols
logic, same 80/20 split, same four targets), but trains a
`RandomForestRegressor` (`n_estimators=200, max_depth=10,
min_samples_split=5, min_samples_leaf=2, n_jobs=-1`) instead of XGBoost.

## Key results (last real run)

| Target | MAE | R² |
|---|---|---|
| TTC_minutes | 113.54 | 0.151 |
| TTT_minutes | 16.25 | -0.267 |
| log_TTC_minutes | 1.18 | 0.121 |
| log_TTT_minutes | 0.82 | 0.295 |

Comparable to XGBoost across all four targets (XGBoost edges out slightly on
R² for TTC/log_TTC/log_TTT; Random Forest has a better — less negative — R²
and lower MAE on raw TTT). Feature importance rankings broadly agree with
XGBoost's (`EdLocationName_base`, `hour`, `daily_arrivals`,
`HoursinEd`/`Age` are consistently high across both algorithms), which is a
useful stability check even without a full Rashomon-set analysis.

## Key decisions / caveats

Same as `xgboost_model.md` — reads the processed CSV directly, no
`preprocessing`/`eda` cross-package imports.

## Depends on

`utils.py` (`save_plot`).
