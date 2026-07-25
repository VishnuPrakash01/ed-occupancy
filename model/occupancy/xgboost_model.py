import os
import sys
import json

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot
from _data import load_hourly, time_split, evaluate

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from xgboost import XGBRegressor

# occupancy/xgboost_model.py - PRIMARY model.
# Predicts ED occupancy (patients_present) 1 hour ahead using XGBoost, with
# the full feature set including lag/rolling occupancy history and hourly
# TriageCategory arrival-count features (arrivals_triage_1.0 ...
# arrivals_triage_5.0, arrivals_triage_UNKNOWN).
#
# Renamed from model/occupancy_with_triage/ - now the only occupancy model
# in the active pipeline (dataset consolidation - see src/main.py
# docstring), so the "_with_triage" suffix was dropped. The old
# pre-TriageCategory version is archived at old_dataset/model/occupancy/.
#
# Time-based split: Train 2014-2022, Val 2023, Test 2024

plot_dir = os.path.join(project_root, "plots", "occupancy", "xgboost")
data_path = os.path.join(project_root, "data", "processed", "processed_hourly_occupancy_with_triagecategory.csv")
models_dir = os.path.join(project_root, "data", "models")
os.makedirs(models_dir, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2014, 2023)
val_years = [2023]
test_years = [2024]

# Mismatch experiment toggle (set by main.py via env var). This hourly file
# has no time_bin_mismatch column, so this is currently a no-op on this dataset.
exclude_mismatches = os.environ.get("EXCLUDE_MISMATCHES", "False") == "True"
run_label = "no_mismatches" if exclude_mismatches else "all_data"
print(f"Timebin Mismatch : exclude_mismatches={exclude_mismatches}  (run: {run_label}, no-op on hourly data)")

model_df, feature_cols = load_hourly(data_path, predict_hours_ahead)
X_train, y_train, X_val, y_val, X_test, y_test = time_split(model_df, feature_cols, train_years, val_years, test_years)

print(f"\nTraining XGBoost model (predicting t+{predict_hours_ahead}h occupancy)...")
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
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)

results = []
for name, X, y in [("Train", X_train, y_train), ("Val", X_val, y_val), ("Test", X_test, y_test)]:
    pred = np.clip(model.predict(X), 0, None)
    results.append(evaluate(name, y, pred))

results_df = pd.DataFrame(results)
print(f"\n{'='*50}")
print("MODEL COMPARISON")
print(f"{'='*50}")
print(results_df.to_string(index=False))

# Actual vs Predicted - test set (first 30 days)
test_pred = np.clip(model.predict(X_test), 0, None)
test_actual = y_test.values
n_plot = min(30 * 24, len(test_actual))

plt.figure(figsize=(16, 5))
plt.plot(test_actual[:n_plot], label="Actual", alpha=0.8, linewidth=1)
plt.plot(test_pred[:n_plot], label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=1, linestyle="--")
plt.title(f"ED Occupancy: Actual vs Predicted (first 30 days of test set, {max(test_years)})")
plt.xlabel("Hours")
plt.ylabel("Patients Present")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "actual_vs_predicted_30d.png")

# Scatter
plt.figure(figsize=(7, 7))
plt.scatter(test_actual, test_pred, alpha=0.1, s=5)
lims = [min(test_actual.min(), test_pred.min()), max(test_actual.max(), test_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual patients present")
plt.ylabel("Predicted patients present")
plt.title(f"Actual vs Predicted Occupancy (Test Set {max(test_years)})")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "scatter_actual_vs_predicted.png")

# Feature importance
importance = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": model.feature_importances_,
}).sort_values("Importance", ascending=False)

plt.figure(figsize=(10, 7))
sns.barplot(data=importance, x="Importance", y="Feature")
plt.title(f"XGBoost Feature Importance — t+{predict_hours_ahead}h Occupancy Prediction")
plt.tight_layout()
save_plot(plot_dir, "feature_importance.png")

print("\nTop 10 features:")
print(importance.head(10).to_string(index=False))

# Average predicted occupancy by hour of day
test_df = X_test.copy()
test_df["predicted"] = test_pred
test_df["actual"] = test_actual
hourly_profile = test_df.groupby("hour_of_day")[["actual", "predicted"]].mean()

plt.figure(figsize=(10, 5))
plt.plot(hourly_profile.index, hourly_profile["actual"], label="Actual", marker="o")
plt.plot(hourly_profile.index, hourly_profile["predicted"], label="Predicted", marker="x", linestyle="--")
plt.title(f"Average ED Occupancy by Hour of Day (Test Set {max(test_years)})")
plt.xlabel("Hour of Day")
plt.ylabel("Mean Patients Present")
plt.xticks(range(0, 24))
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "occupancy_by_hour_of_day.png")

# Save predictions
test_out = model_df[model_df["year"].isin(test_years)][["year"]].copy()
test_out["actual"] = y_test.values
test_out["predicted"] = test_pred
test_out["error"] = test_out["actual"] - test_out["predicted"]
test_out["run"] = run_label

out_path = os.path.join(models_dir, f"occupancy_predictions_{max(test_years)}_xgboost_{run_label}.csv")
test_out.to_csv(out_path)
print(f"\nSaved: {out_path}")

# Persist the fitted model + its feature column order, so other scripts
# can reload it without retraining.
model_path = os.path.join(models_dir, "occupancy_xgboost_model.joblib")
joblib.dump(model, model_path)
meta_path = os.path.join(models_dir, "occupancy_xgboost_model_meta.json")
with open(meta_path, "w") as f:
    json.dump({"feature_cols": feature_cols, "predict_hours_ahead": predict_hours_ahead,
               "ed_capacity": 57, "test_years": list(test_years)}, f, indent=2)
print(f"Saved model: {model_path}")
print(f"Saved metadata: {meta_path}")

print(f"\nOccupancy XGBoost model complete. [{run_label}]")
