import sys
import json
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
model_dir = Path(__file__).resolve().parent.parent.parent
if str(model_dir) not in sys.path:
    sys.path.insert(0, str(model_dir))

from utils import save_plot
from _data import load_hourly, time_split, evaluate

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from xgboost import XGBRegressor

# primary_models/occupancy/xgboost_model_train2017.py
#
# Same architecture, features, and split length as xgboost_model.py (the
# 2014-start PRIMARY model), except the training window starts in 2017
# instead of 2014 - built to resolve a discrepancy flagged in the
# supervisor meeting: the model was reported to Alison as "trained from
# 2017 onwards", but xgboost_model.py actually trains from 2014 using an
# UNKNOWN-bucket workaround for TriageCategory (which is ~100%/91.8% missing
# in 2014/2015/2016, before electronic capture started in 2017 - see
# features.py header). Per the follow-up decision ("Build both, compare"),
# this script is the 2017-start counterpart, evaluated head-to-head against
# xgboost_model.py on the identical test year.
#
# Time-based split: Train 2017-2022, Val 2023, Test 2024 (same val/test
# years as xgboost_model.py; only the training start year changes).

plot_dir = project_root / "plots" / "primary_models" / "occupancy" / "xgboost_train2017"
data_path = project_root / "data" / "processed" / "processed_hourly_occupancy_with_triagecategory.csv"
models_dir = project_root / "data" / "models" / "occupancy"
models_dir.mkdir(parents=True, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2017, 2023)
val_years = [2023]
test_years = [2024]

model_df, feature_cols = load_hourly(data_path, predict_hours_ahead)
X_train, y_train, X_val, y_val, X_test, y_test = time_split(model_df, feature_cols, train_years, val_years, test_years)

print(f"\nTraining XGBoost model (predicting t+{predict_hours_ahead}h occupancy, TRAIN 2017-2022 variant)...")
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
print("MODEL COMPARISON (train 2017-2022 variant)")
print(f"{'='*50}")
print(results_df.to_string(index=False))

# Head-to-head against the 2014-start model, if it has already been run
baseline_meta_path = models_dir / "occupancy_xgboost_model_meta.json"
baseline_pred_path = models_dir / "occupancy_predictions_2024_xgboost_all_data.csv"
if baseline_pred_path.exists():
    baseline_out = pd.read_csv(baseline_pred_path, index_col=0)
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    b_mae = mean_absolute_error(baseline_out["actual"], baseline_out["predicted"])
    b_rmse = mean_squared_error(baseline_out["actual"], baseline_out["predicted"]) ** 0.5
    b_r2 = r2_score(baseline_out["actual"], baseline_out["predicted"])
    test_row = results_df[results_df["split"] == "Test"].iloc[0]
    print(f"\n{'='*50}")
    print("TRAIN-WINDOW COMPARISON (Test 2024) — 2014-start vs 2017-start")
    print(f"{'='*50}")
    compare_df = pd.DataFrame([
        {"train_window": "2014-2022 (PRIMARY)", "MAE": round(b_mae, 3), "RMSE": round(b_rmse, 3), "R2": round(b_r2, 4)},
        {"train_window": "2017-2022 (this run)", "MAE": test_row["MAE"], "RMSE": test_row["RMSE"], "R2": test_row["R2"]},
    ])
    print(compare_df.to_string(index=False))
    comparison_path = models_dir / "occupancy_train_window_comparison.csv"
    compare_df.to_csv(comparison_path, index=False)
    print(f"\nSaved: {comparison_path}")
else:
    print(f"\n[Note] {baseline_pred_path} not found yet - run primary_models/occupancy/xgboost_model.py "
          f"first (or via main.py) to get the 2014-start comparison numbers.")

# Actual vs Predicted - test set (first 30 days)
test_pred = np.clip(model.predict(X_test), 0, None)
test_actual = y_test.values
n_plot = min(30 * 24, len(test_actual))

plt.figure(figsize=(16, 5))
plt.plot(test_actual[:n_plot], label="Actual", alpha=0.8, linewidth=1)
plt.plot(test_pred[:n_plot], label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=1, linestyle="--")
plt.title(f"ED Occupancy (train 2017-2022): Actual vs Predicted (first 30 days, {max(test_years)})")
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
plt.title(f"Actual vs Predicted Occupancy - train 2017-2022 (Test Set {max(test_years)})")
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
plt.title(f"XGBoost Feature Importance (train 2017-2022) — t+{predict_hours_ahead}h Occupancy Prediction")
plt.tight_layout()
save_plot(plot_dir, "feature_importance.png")

print("\nTop 10 features:")
print(importance.head(10).to_string(index=False))

# Save predictions
test_out = model_df[model_df["year"].isin(test_years)][["year"]].copy()
test_out["actual"] = y_test.values
test_out["predicted"] = test_pred
test_out["error"] = test_out["actual"] - test_out["predicted"]

out_path = models_dir / f"occupancy_predictions_{max(test_years)}_xgboost_train2017.csv"
test_out.to_csv(out_path)
print(f"\nSaved: {out_path}")

model_path = models_dir / "occupancy_xgboost_model_train2017.joblib"
joblib.dump(model, model_path)
meta_path = models_dir / "occupancy_xgboost_model_train2017_meta.json"
with open(meta_path, "w") as f:
    json.dump({"feature_cols": feature_cols, "predict_hours_ahead": predict_hours_ahead,
               "ed_capacity": 57, "train_years": [min(train_years), max(train_years)],
               "test_years": list(test_years)}, f, indent=2)
print(f"Saved model: {model_path}")
print(f"Saved metadata: {meta_path}")

print(f"\nOccupancy (train 2017-2022) XGBoost model complete.")
