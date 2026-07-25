"""
post_covid19/_data.py
Shared feature engineering + time-based train/val/test split for the
post-COVID recovery occupancy models (XGBoost and Random Forest).

Renamed from model/post_covid19_with_triage/ - now the only post-COVID
recovery model in the active pipeline (dataset consolidation - see
src/main.py docstring), so the "_with_triage" suffix was dropped. Includes
the six hourly TriageCategory arrival-count columns (arrivals_triage_1.0 ...
arrivals_triage_5.0, arrivals_triage_UNKNOWN - UNKNOWN dominates pre-2017,
see features.py header) in feature_cols. The old pre-TriageCategory version
is archived at old_dataset/model/post_covid19/_data.py.

Reads data/processed/processed_hourly_occupancy_with_triagecategory.csv
(preprocessing.py step 10) - season/day_name are already label-encoded
there, so no encoding happens here.

Split: train_years = range(2014, 2019), val_years = [2019],
test_years = [2022, 2023, 2024] (2020-2021 deliberately excluded).

time_split()/evaluate()/the lag-and-rolling-feature block used to be
defined locally here (identically to model/occupancy, model/covid19,
model/triage_occupancy) - now shared via utils.py (2026-07-25 cleanup
pass). Re-exported below so `from _data import load_hourly, time_split,
evaluate` in xgboost_model.py / randomforest_model.py keeps working
unchanged. utils.time_split() prints the test-year range as "min-max"
whenever it spans more than one year, so the printed "2022-2024" label
here is unchanged.
"""

import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd

from utils import add_lag_roll_features, evaluate, time_split  # noqa: F401 (time_split/evaluate re-exported)

target_col = "patients_present"
lag_hours = [1, 2, 4, 8, 24, 168]
roll_windows = [4, 24]

triage_cols = [
    "arrivals_triage_1.0", "arrivals_triage_2.0", "arrivals_triage_3.0",
    "arrivals_triage_4.0", "arrivals_triage_5.0", "arrivals_triage_UNKNOWN",
]


def load_hourly(hourly_path, predict_hours_ahead=1):
    hourly = pd.read_csv(hourly_path, index_col="datetime", parse_dates=True)
    print(f"Loaded hourly data: {hourly.shape[0]:,} rows")
    print(f"Date range: {hourly.index.min()} to {hourly.index.max()}")

    lag_cols, roll_cols = add_lag_roll_features(hourly, target_col, lag_hours, roll_windows)
    hourly["target"] = hourly[target_col].shift(-predict_hours_ahead)

    feature_cols = lag_cols + roll_cols + [
        "hour_of_day", "day_of_week", "month", "is_weekend", "week_of_year",
        "season", "day_name",
        "arrivals",
        *triage_cols,
        "avg_concurrent",
        "admission_load_ratio",
    ]

    cols = [c for c in feature_cols if c in hourly.columns]
    missing_triage = [c for c in triage_cols if c not in hourly.columns]
    if missing_triage:
        print(f"WARNING: expected TriageCategory columns not found in {hourly_path}: {missing_triage}")

    model_df = hourly[cols + ["target", "year"]].dropna()
    print(f"Rows after dropping NaN: {len(model_df):,}")
    return model_df, cols
