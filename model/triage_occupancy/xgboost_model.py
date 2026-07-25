import os
import sys
import json

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot
from _data import load_hourly, time_split, evaluate, TRIAGE_LEVELS

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from xgboost import XGBRegressor

# triage_occupancy/xgboost_model.py
#
# Phase 1 of the triage-based staff allocation roadmap (see conversation/
# meeting notes; also flagged as an open item in MDs/Project_Memory.md
# section 6). Instead of predicting total patients_present
# (model/occupancy/), this predicts each TriageCategory level's OWN
# concurrent census (patients_present_triage_<level>) 1 hour ahead - one
# XGBoost model per level, looped below, same architecture/split as
# occupancy/xgboost_model.py (lag_1h/2h/4h/8h/24h/168h + roll_mean_4h/24h +
# roll_std_24h computed on that level's own census, plus calendar/arrivals/
# staffing context).
#
# Purpose: a future staffing-allocation layer needs to know how many
# triage-1 (most acute) vs triage-5 (least acute) patients are expected to
# be present, not just the blended total, so acuity-specific staffing
# ratios can eventually be applied. This script is the first check on
# whether that's even predictable per level - if the model can't track
# triage-1 census well, that's a real constraint on the allocation idea,
# not just a modelling detail. Real-data sanity check (see features.py
# section 3c): mean concurrent census by level is heavily skewed toward
# triage 3 (~36 patients) and the pre-2017 UNKNOWN bucket (~32), with
# triage 1 and 5 both rare (<1 patient on average) - expect the rare
# levels to be much harder to predict well in absolute R2 terms simply
# because there's so little signal/variance to explain.
#
# NOTE: this uses XGBoost (black-box), matching the rest of this pipeline -
# NOT the sparse/interpretable model families (Lasso, shallow trees) that
# MDs/Literature Review - Inferring Staffing Allocation....pdf specifically
# argues for when inferring staffing *allocation* itself. This script is
# scoped to "can we predict acuity-level census at all", a precursor step,
# not the allocation-share inference the literature review describes -
# see Project_Memory.md section 6 for the still-open reconciliation.
#
# Time-based split: Train 2014-2022, Val 2023, Test 2024 (same PRIMARY
# split as occupancy/xgboost_model.py, for direct comparison).
#
# REQUIRES: src/features.py must have been re-run with the Phase 1
# extension (patients_present_triage_<level> columns - section 3c) and
# src/preprocessing.py re-run after that, before this script can find its
# target columns.

plot_dir_root = os.path.join(project_root, "plots", "triage_occupancy", "xgboost")
data_path = os.path.join(project_root, "data", "processed", "processed_hourly_occupancy_with_triagecategory.csv")
models_dir = os.path.join(project_root, "data", "models", "triage_occupancy")
os.makedirs(models_dir, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2014, 2023)
val_years = [2023]
test_years = [2024]

all_results = []
importance_by_level = {}

for level in TRIAGE_LEVELS:
    print(f"\n{'='*60}")
    print(f"TRIAGE LEVEL: {level}")
    print(f"{'='*60}")

    plot_dir = os.path.join(plot_dir_root, f"triage_{level}")

    model_df, feature_cols = load_hourly(data_path, level, predict_hours_ahead)
    X_train, y_train, X_val, y_val, X_test, y_test = time_split(
        model_df, feature_cols, train_years, val_years, test_years
    )

    model = XGBRegressor(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=20,
        eval_metric="mae",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    for split_name, X, y in [("Train", X_train, y_train), ("Val", X_val, y_val), ("Test", X_test, y_test)]:
        pred = np.clip(model.predict(X), 0, None)
        result = evaluate(f"triage {level} / {split_name}", y, pred)
        result["triage_level"] = level
        result["split"] = split_name
        all_results.append(result)

    test_pred = np.clip(model.predict(X_test), 0, None)
    test_actual = y_test.values
    n_plot = min(30 * 24, len(test_actual))

    plt.figure(figsize=(16, 5))
    plt.plot(test_actual[:n_plot], label="Actual", alpha=0.8, linewidth=1)
    plt.plot(test_pred[:n_plot], label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=1, linestyle="--")
    plt.title(f"Triage {level} concurrent census: Actual vs Predicted (first 30 days, {max(test_years)})")
    plt.xlabel("Hours")
    plt.ylabel(f"Patients Present (triage {level})")
    plt.legend()
    plt.tight_layout()
    save_plot(plot_dir, "actual_vs_predicted_30d.png")

    importance = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)
    importance_by_level[level] = importance

    plt.figure(figsize=(10, 7))
    sns.barplot(data=importance.head(15), x="Importance", y="Feature")
    plt.title(f"XGBoost Feature Importance — triage {level} census, t+{predict_hours_ahead}h")
    plt.tight_layout()
    save_plot(plot_dir, "feature_importance.png")

    print(f"\nTop 5 features (triage {level}):")
    print(importance.head(5).to_string(index=False))

    test_out = model_df[model_df["year"].isin(test_years)][["year"]].copy()
    test_out["actual"] = y_test.values
    test_out["predicted"] = test_pred
    test_out["error"] = test_out["actual"] - test_out["predicted"]
    out_path = os.path.join(models_dir, f"triage_occupancy_predictions_{max(test_years)}_xgboost_triage{level}.csv")
    test_out.to_csv(out_path)
    print(f"Saved: {out_path}")

    model_path = os.path.join(models_dir, f"triage_occupancy_xgboost_model_triage{level}.joblib")
    joblib.dump(model, model_path)
    meta_path = os.path.join(models_dir, f"triage_occupancy_xgboost_model_triage{level}_meta.json")
    with open(meta_path, "w") as f:
        json.dump({"feature_cols": feature_cols, "predict_hours_ahead": predict_hours_ahead,
                   "triage_level": level, "test_years": list(test_years)}, f, indent=2)

results_df = pd.DataFrame(all_results)[["triage_level", "split", "MAE", "RMSE", "R2"]]
print(f"\n{'='*60}")
print("TRIAGE-STRATIFIED OCCUPANCY — all levels, all splits")
print(f"{'='*60}")
print(results_df.to_string(index=False))

test_df = results_df[results_df["split"] == "Test"].set_index("triage_level")
print(f"\n{'='*60}")
print("TEST-SET COMPARISON ACROSS TRIAGE LEVELS")
print(f"{'='*60}")
print(test_df[["MAE", "RMSE", "R2"]].to_string())

# Plot: Test R2 by triage level (negative-safe ylim, since a rare/low-
# variance level could plausibly land near or below 0 - same pattern seen
# on the baseline COVID-19 split earlier in this project)
order = [lvl for lvl in TRIAGE_LEVELS if lvl in test_df.index]
plt.figure(figsize=(9, 5))
bars = plt.bar(order, test_df.loc[order, "R2"], color="#4a6fa5")
plt.ylabel("Test R²")
plt.xlabel("Triage level")
plt.title("Triage-stratified occupancy — Test R² by triage level")
r2_min = min(0, test_df["R2"].min())
r2_max = max(1.0, test_df["R2"].max())
r2_pad = 0.12 * (r2_max - r2_min)
plt.ylim(r2_min - r2_pad, r2_max + r2_pad)
plt.axhline(0, color="black", linewidth=0.8)
for bar, v in zip(bars, test_df.loc[order, "R2"]):
    plt.text(bar.get_x() + bar.get_width() / 2, v + (0.02 if v >= 0 else -0.06), f"{v:.3f}", ha="center")
plt.tight_layout()
save_plot(plot_dir_root, "test_r2_by_triage_level.png")

out_path = os.path.join(models_dir, "triage_occupancy_xgboost_all_levels.csv")
results_df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

print("\nTriage-stratified occupancy (XGBoost, all levels) complete.")
