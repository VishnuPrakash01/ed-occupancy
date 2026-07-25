# model/covid19/randomforest_model.py

## Purpose

Random Forest counterpart to `model/covid19/xgboost_model.py` — same
pre-pandemic train/val, pandemic-year test split.

## Input

- `data/processed/processed_hourly_occupancy.csv`.
- Shared feature engineering from `model/covid19/_data.py`.

## Outputs

- `plots/covid19/randomforest/`: same four plot types as the COVID-19
  XGBoost script (including the full-test-year plot).
- `data/models/covid19_predictions_2020_randomforest.csv`.

## What it does

Same train 2014–2018 / val 2019 / test 2020 split as the COVID-19 XGBoost
script, but trains a `RandomForestRegressor` (`n_estimators=300,
max_depth=12, min_samples_split=5, min_samples_leaf=2`) instead.

## Key results (last real run)

| Split | MAE | RMSE | R² |
|---|---|---|---|
| Train | 2.767 | 3.514 | 0.9534 |
| Val | 3.921 | 4.964 | 0.9220 |
| Test | 5.304 | 6.881 | 0.8811 |

18 features (down from 22, same removal as `model/occupancy/`). Still the
**weakest test-set performance of all four occupancy-family models**
(occupancy XGBoost/RF, covid19 XGBoost/RF) — R² drops to 0.8811, MAE to
5.304. Random Forest degrades more than XGBoost does when tested on the
pandemic year, and more than either algorithm does on the (non-pandemic)
2024 test year. `lag_1h` dominates even more heavily here (0.763
importance) than in any other variant, followed by `hour_of_day` (0.108)
and `arrivals` (0.086).

## Key decisions / caveats

Taken together, the four occupancy-family test results (occupancy-XGB
R²=0.9201, occupancy-RF R²=0.9178, covid19-XGB R²=0.8872, covid19-RF
R²=0.8811) form a consistent ordering: XGBoost > Random Forest, and 2024
(in-distribution, post-pandemic-normalized) > 2020 (the actual pandemic
year, genuine distribution shift). This is a coherent, defensible finding
for a thesis discussion section on model robustness under demand shocks.

## Depends on

`model/covid19/_data.py`, `utils.py`.
