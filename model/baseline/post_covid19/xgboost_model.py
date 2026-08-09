import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
baseline_dir = Path(__file__).resolve().parent.parent
if str(baseline_dir) not in sys.path:
    sys.path.insert(0, str(baseline_dir))

from utils import save_plot
from _data import load_hourly, time_split, evaluate

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor

# baseline/post_covid19/xgboost_model.py
#
# Same no-lag/no-rolling baseline architecture as baseline/occupancy/
# xgboost_model.py (calendar, arrivals, TriageCategory arrival-mix, staffing
# only - no lag_*/roll_* history of the target), but evaluated on the
# post-COVID split instead of the PRIMARY split: trained on pre-pandemic
# data only (2014-2018), validated on 2019, tested on the post-pandemic
# recovery years (2022-2024), with 2020-2021 deliberately excluded - same
# split as model/primary_models/post_covid19/. Mirrors primary_models/occupancy/xgboost_model_train2017.py's
# pattern of reusing an existing _data.py with a different split.
#
# Purpose: check whether the "context only, no recent-occupancy history"
# ceiling seen on the PRIMARY split (baseline/occupancy/xgboost_model.py,
# Test R2 ~0.45) holds up when the model has to generalise across the
# COVID-19 demand shock instead of just a normal year-to-year gap.
#
# Time-based split: Train 2014-2018, Val 2019, Test 2022-2024

plot_dir = project_root / "plots" / "baseline" / "post_covid19" / "xgboost"
data_path = project_root / "data" / "processed" / "processed_hourly_occupancy_with_triagecategory.csv"
models_dir = project_root / "data" / "models" / "baseline"
models_dir.mkdir(parents=True, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2014, 2019)
val_years = [2019]
test_years = [2022, 2023, 2024]

model_df, feature_cols = load_hourly(data_path, predict_hours_ahead)
X_train, y_train, X_val, y_val, X_test, y_test = time_split(model_df, feature_cols, train_years, val_years, test_years)

print(f"\nTraining XGBoost baseline model (predicting t+{predict_hours_ahead}h occupancy, no lag/rolling features, post-COVID recovery test)...")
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

# Head-to-head against the PRIMARY-split baseline, if it has already been run
primary_pred_path = models_dir / "baseline_predictions_2024_xgboost.csv"
if primary_pred_path.exists():
    primary_out = pd.read_csv(primary_pred_path, index_col=0)
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    p_mae = mean_absolute_error(primary_out["actual"], primary_out["predicted"])
    p_rmse = mean_squared_error(primary_out["actual"], primary_out["predicted"]) ** 0.5
    p_r2 = r2_score(primary_out["actual"], primary_out["predicted"])
    test_row = results_df[results_df["split"] == "Test"].iloc[0]
    print(f"\n{'='*50}")
    print("SPLIT COMPARISON — PRIMARY (2024) vs post-COVID recovery (2022-2024)")
    print(f"{'='*50}")
    compare_df = pd.DataFrame([
        {"split": "PRIMARY (train 2014-22/val 2023/test 2024)", "MAE": round(p_mae, 3), "RMSE": round(p_rmse, 3), "R2": round(p_r2, 4)},
        {"split": "post-COVID (train 2014-18/val 2019/test 2022-24)", "MAE": test_row["MAE"], "RMSE": test_row["RMSE"], "R2": test_row["R2"]},
    ])
    print(compare_df.to_string(index=False))
    comparison_path = models_dir / "baseline_split_comparison_xgboost.csv"
    compare_df.to_csv(comparison_path, index=False)
    print(f"\nSaved: {comparison_path}")
else:
    print(f"\n[Note] {primary_pred_path} not found yet - run baseline/xgboost_model.py "
          f"first (or via main.py) to get the PRIMARY-split comparison numbers.")

# Actual vs Predicted - test set (first 30 days of the test period, 2022)
test_pred = np.clip(model.predict(X_test), 0, None)
test_actual = y_test.values
n_plot = min(30 * 24, len(test_actual))

plt.figure(figsize=(16, 5))
plt.plot(test_actual[:n_plot], label="Actual", alpha=0.8, linewidth=1)
plt.plot(test_pred[:n_plot], label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=1, linestyle="--")
plt.title(f"ED Occupancy (baseline, no lag/rolling): Actual vs Predicted (first 30 days, {min(test_years)} - post-COVID recovery)")
plt.xlabel("Hours")
plt.ylabel("Patients Present")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "actual_vs_predicted_30d.png")

# Full test period
plt.figure(figsize=(16, 5))
plt.plot(test_actual, label="Actual", alpha=0.8, linewidth=0.6)
plt.plot(test_pred, label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=0.6, linestyle="--")
plt.title(f"ED Occupancy (baseline, no lag/rolling): Actual vs Predicted, Full Test Period {min(test_years)}-{max(test_years)}")
plt.xlabel("Hours")
plt.ylabel("Patients Present")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "actual_vs_predicted_full_period.png")

# Scatter
plt.figure(figsize=(7, 7))
plt.scatter(test_actual, test_pred, alpha=0.1, s=5)
lims = [min(test_actual.min(), test_pred.min()), max(test_actual.max(), test_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual patients present")
plt.ylabel("Predicted patients present")
plt.title(f"Actual vs Predicted Occupancy - baseline, no lag/rolling (Test Set {min(test_years)}-{max(test_years)})")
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
plt.title(f"XGBoost Feature Importance (baseline, no lag/rolling) — t+{predict_hours_ahead}h Occupancy (post-COVID recovery)")
plt.tight_layout()
save_plot(plot_dir, "feature_importance.png")

print("\nTop 10 features:")
print(importance.head(10).to_string(index=False))

# Save predictions
test_out = model_df[model_df["year"].isin(test_years)][["year"]].copy()
test_out["actual"] = y_test.values
test_out["predicted"] = test_pred
test_out["error"] = test_out["actual"] - test_out["predicted"]

out_path = models_dir / f"baseline_predictions_{min(test_years)}_{max(test_years)}_xgboost_postcovid19.csv"
test_out.to_csv(out_path)
print(f"\nSaved: {out_path}")
print("\nBaseline (no lag/rolling, post-COVID recovery) XGBoost occupancy model complete.")
