"""
model/_data.py
Shared feature engineering + time-based train/val/test split for every
FULL (with lag/rolling) occupancy model - occupancy (PRIMARY), covid19,
post_covid19, and lasso all import this same file. This is the full
counterpart to model/baseline/_data.py (which deliberately omits lag_*/
roll_* features): it predicts patients_present `predict_hours_ahead` hours
ahead using calendar, arrivals, TriageCategory arrival-mix, staffing
features, AND lag/rolling history of the target itself
(lag_1h/2h/4h/8h/24h/168h, roll_mean_4h/24h, roll_std_24h - see
utils.add_lag_roll_features()).

Reads data/processed/processed_hourly_occupancy_with_triagecategory.csv
(preprocessing.py step 10) - season/day_name are already label-encoded
there, so no encoding happens here.

load_hourly() itself doesn't fix a split - each calling script (in
model/occupancy/, model/covid19/, model/post_covid19/, or model/lasso/)
passes its own train/val/test years to time_split(). See the calling
script's own header comment for which split it uses and why. Also used
directly by model/occupancy/xgboost_model_train2017.py and both
hyperparameter_sweep.py scripts, which reuse this same file with their own
split/grid on top.

model/triage_occupancy/_data.py is NOT part of this consolidation - it
predicts a single TriageCategory level's own concurrent census rather than
total patients_present, with a materially different load_hourly() (level
selection, different target column), so it stays as its own file.

2026-08 consolidation: this used to be four near-identical per-folder
copies (model/{occupancy,covid19,post_covid19,lasso}/_data.py), kept
separate under a self-contained-copy convention. Since the four copies
were identical except for their docstrings, they were consolidated into
this single shared file - each importing script now adds model/ to
sys.path before `from _data import ...` (see the calling script's import
block). time_split()/evaluate()/add_lag_roll_features() are themselves
shared via utils.py (2026-07-25 cleanup pass); re-exported below so
`from _data import load_hourly, time_split, evaluate` keeps working
unchanged in every calling script.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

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
