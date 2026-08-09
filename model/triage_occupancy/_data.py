"""
triage_occupancy/_data.py
Shared feature engineering + time-based train/val/test split for the
triage-stratified occupancy models - Phase 1 of the triage-based staff
allocation roadmap (see conversation/meeting notes; also flagged as an
open item in MDs/Project_Memory.md section 6, reconciling the Literature
Review's staffing-allocation framing with the actual pipeline).

Unlike primary_models/occupancy/_data.py (which predicts total patients_present), this
predicts ONE TriageCategory level's own concurrent census
(patients_present_triage_<level>) `predict_hours_ahead` hours ahead, so a
future staffing-allocation layer can apply acuity-specific ratios instead
of a single blended one. Call load_hourly() once per triage level (see
xgboost_model.py in this folder, which loops over all six).

Reads data/processed/processed_hourly_occupancy_with_triagecategory.csv.
Requires src/features.py to have been re-run with the Phase 1 sweep-line
extension (patients_present_triage_1.0 ... _5.0, _UNKNOWN columns - see
features.py section 3c) and src/preprocessing.py re-run after that, before
these target columns will exist in the processed file.

time_split()/evaluate()/the lag-and-rolling-feature block used to be
defined locally here (identically to model/occupancy, model/covid19,
model/post_covid19) - now shared via utils.py (2026-07-25 cleanup pass).
Re-exported below so `from _data import load_hourly, time_split, evaluate`
in xgboost_model.py keeps working unchanged.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd

from utils import add_lag_roll_features, evaluate, time_split  # noqa: F401 (time_split/evaluate re-exported)

TRIAGE_LEVELS = ["1.0", "2.0", "3.0", "4.0", "5.0", "UNKNOWN"]

lag_hours = [1, 2, 4, 8, 24, 168]
roll_windows = [4, 24]

triage_arrival_cols = [f"arrivals_triage_{lvl}" for lvl in TRIAGE_LEVELS]

# Context features: same calendar/arrivals/staffing signals as
# primary_models/occupancy/_data.py, minus the aggregate patients_present's own
# lag/rolling (those get rebuilt per-level below, on the level's own
# census instead of the pooled total).
context_cols = [
    "hour_of_day", "day_of_week", "month", "is_weekend", "week_of_year",
    "season", "day_name",
    "arrivals",
    *triage_arrival_cols,
    "avg_concurrent",
    "admission_load_ratio",
]


def load_hourly(hourly_path, triage_level, predict_hours_ahead=1):
    """Build the model_df + feature_cols for ONE triage level's own census."""
    if triage_level not in TRIAGE_LEVELS:
        raise ValueError(f"triage_level must be one of {TRIAGE_LEVELS}, got {triage_level!r}")

    target_col = f"patients_present_triage_{triage_level}"
    hourly = pd.read_csv(hourly_path, index_col="datetime", parse_dates=True)

    if target_col not in hourly.columns:
        raise KeyError(
            f"{target_col} not found in {hourly_path}. Re-run src/features.py (Phase 1 "
            f"per-triage sweep-line extension - section 3c) and then src/preprocessing.py "
            f"before running triage_occupancy models."
        )

    print(f"Loaded hourly data: {hourly.shape[0]:,} rows, target={target_col}")
    print(f"Date range: {hourly.index.min()} to {hourly.index.max()}")

    lag_cols, roll_cols = add_lag_roll_features(hourly, target_col, lag_hours, roll_windows)
    hourly["target"] = hourly[target_col].shift(-predict_hours_ahead)

    available_context = [c for c in context_cols if c in hourly.columns]
    missing_context = [c for c in context_cols if c not in hourly.columns]
    if missing_context:
        print(f"WARNING: expected context columns not found in {hourly_path}: {missing_context}")

    feature_cols = lag_cols + roll_cols + available_context

    model_df = hourly[feature_cols + ["target", "year"]].dropna()
    print(f"Rows after dropping NaN: {len(model_df):,}")
    return model_df, feature_cols
