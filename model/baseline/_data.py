"""
baseline/_data.py
Shared feature engineering + time-based train/val/test split for every
baseline model (XGBoost, Random Forest, Lasso) across every split -
occupancy (PRIMARY), covid19, post_covid19, and lasso all import this same
file. "Baseline" means the no-lag/no-rolling-window counterpart to the
full models in model/{occupancy,covid19,post_covid19,lasso}/_data.py: it
predicts patients_present `predict_hours_ahead` hours ahead from calendar,
arrivals, TriageCategory arrival-mix, and staffing features only - no
lag_*/roll_* history of the target itself. It exists to show what's
predictable from context alone, without leaning on "occupancy an hour ago
looked like this".

Reads data/processed/processed_hourly_occupancy_with_triagecategory.csv
(preprocessing.py step 10) - season/day_name are already label-encoded
there, so no encoding happens here.

load_hourly() itself doesn't fix a split - each calling script (in
baseline/occupancy/, baseline/covid19/, baseline/post_covid19/, or
baseline/lasso/) passes its own train/val/test years to time_split(). See
the calling script's own header comment for which split it uses and why.

2026-08 consolidation: this used to be four near-identical per-folder
copies (baseline/{occupancy,covid19,post_covid19,lasso}/_data.py), kept
separate under a self-contained-copy convention. Since the four copies
were byte-identical except for their docstrings, they were consolidated
into this single shared file - each importing script now adds
model/baseline/ to sys.path before `from _data import ...` (see the
calling script's import block).
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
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
