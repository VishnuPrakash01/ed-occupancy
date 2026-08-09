"""
baseline/occupancy/_data.py
Shared feature engineering + time-based train/val/test split for the
baseline occupancy models (XGBoost and Random Forest) - the FULL occupancy
model WITHOUT lag/rolling-window features.

This is the no-lag/no-rolling counterpart to model/occupancy/_data.py: it
predicts patients_present `predict_hours_ahead` hours ahead from calendar,
arrivals, TriageCategory arrival-mix, and staffing features only - no
lag_*/roll_* history of the target itself. It exists to show what's
predictable from context alone, without leaning on "occupancy an hour ago
looked like this" - a no-lag ablation slice promoted into its own
standalone baseline model, trained/evaluated with the PRIMARY split for
direct comparison against model/occupancy/.

Reads data/processed/processed_hourly_occupancy_with_triagecategory.csv
(preprocessing.py step 10) - season/day_name are already label-encoded
there, so no encoding happens here.

load_hourly() itself doesn't fix a split - the calling script passes its
own train/val/test years to time_split(). This copy is paired with the
PRIMARY split (train 2014-2022 / val 2023 / test 2024), used by the
xgboost_model.py/randomforest_model.py in this same folder. Identical
copies of this file also live in baseline/covid19/, baseline/post_covid19/,
and baseline/lasso/ (2026-08 folder-per-split reorganisation) - kept
per-folder rather than imported across folders, matching the existing
self-contained-copy convention already used by model/lasso/_data.py etc.

time_split()/evaluate() used to be defined locally here (identically to
every other model/*/_data.py) - now shared via utils.py (2026-07-25
cleanup pass). Re-exported below so `from _data import load_hourly,
time_split, evaluate` in xgboost_model.py / randomforest_model.py keeps
working unchanged. No add_lag_roll_features() import here - this baseline
deliberately has no lag_*/roll_* features (see module docstring above).
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd

from utils import evaluate, time_split  # noqa: F401 (re-exported)

target_col = "patients_present"

triage_cols = [
    "arrivals_triage_1.0", "arrivals_triage_2.0", "arrivals_triage_3.0",
    "arrivals_triage_4.0", "arrivals_triage_5.0", "arrivals_triage_UNKNOWN",
]

# No lag_*/roll_* features here - that's the entire point of this baseline.
feature_cols = [
    "hour_of_day", "day_of_week", "month", "is_weekend", "week_of_year",
    "season", "day_name",
    "arrivals",
    *triage_cols,
    "avg_concurrent",
    "admission_load_ratio",
]


def load_hourly(hourly_path, predict_hours_ahead=1):
    hourly = pd.read_csv(hourly_path, index_col="datetime", parse_dates=True)
    print(f"Loaded hourly data: {hourly.shape[0]:,} rows")
    print(f"Date range: {hourly.index.min()} to {hourly.index.max()}")

    hourly["target"] = hourly[target_col].shift(-predict_hours_ahead)

    cols = [c for c in feature_cols if c in hourly.columns]
    missing_triage = [c for c in triage_cols if c not in hourly.columns]
    if missing_triage:
        print(f"WARNING: expected TriageCategory columns not found in {hourly_path}: {missing_triage}")

    model_df = hourly[cols + ["target", "year"]].dropna()
    print(f"Rows after dropping NaN: {len(model_df):,}")
    return model_df, cols
