import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot
from _data import load_hourly, time_split, evaluate

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor

# post_covid19/xgboost_model.py - post-COVID recovery occupancy model.
# Same architecture as occupancy/xgboost_model.py: trained on pre-pandemic
# data only (train 2014-2018, val 2019), then tested on the post-pandemic
# recovery years (2022-2024), with 2020-2021 deliberately excluded.
#
# Renamed from model/post_covid19_with_triage/ - now the only post-COVID
# recovery model in the active pipeline (dataset consolidation - see
# src/main.py docstring), so the "_with_triage" suffix was dropped. The old
# pre-TriageCategory version is archived at old_dataset/model/post_covid19/.
#
# Time-based split: Train 2014-2018, Val 2019, Test 2022-2024

plot_dir = os.path.join(project_root, "plots", "post_covid19", "xgboost")
data_path = os.path.join(project_root, "data", "processed", "processed_hourly_occupancy_with_triagecategory.csv")
models_dir = os.path.join(project_root, "data", "models")
os.makedirs(models_dir, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2014, 2019)
val_years = [2019]
test_years = [2022, 2023, 2024]

model_df, feature_cols = load_hourly(data_path, predict_hours_ahead)
X_train, y_train, X_val, y_val, X_test, y_test = time_split(model_df, feature_cols, train_years, val_years, test_years)

print(f"\nTraining XGBoost model (predicting t+{predict_hours_ahead}h occupancy, post-COVID recovery test)...")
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

# Actual vs Predicted - test set (first 30 days of the test period, 2022)
test_pred = np.clip(model.predict(X_test), 0, None)
test_actual = y_test.values
n_plot = min(30 * 24, len(test_actual))

plt.figure(figsize=(16, 5))
plt.plot(test_actual[:n_plot], label="Actual", alpha=0.8, linewidth=1)
plt.plot(test_pred[:n_plot], label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=1, linestyle="--")
plt.title(f"ED Occupancy: Actual vs Predicted (first 30 days of test set, {min(test_years)} - post-COVID recovery)")
plt.xlabel("Hours")
plt.ylabel("Patients Present")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "actual_vs_predicted_30d.png")

# Full test period, to show how the pre-pandemic-trained model behaves
# once demand has (partly) normalised again
plt.figure(figsize=(16, 5))
plt.plot(test_actual, label="Actual", alpha=0.8, linewidth=0.6)
plt.plot(test_pred, label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=0.6, linestyle="--")
plt.title(f"ED Occupancy: Actual vs Predicted, Full Test Period {min(test_years)}-{max(test_years)}")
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
plt.title(f"Actual vs Predicted Occupancy (Test Set {min(test_years)}-{max(test_years)})")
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
plt.title(f"XGBoost Feature Importance — t+{predict_hours_ahead}h Occupancy Prediction (post-COVID recovery)")
plt.tight_layout()
save_plot(plot_dir, "feature_importance.png")

print("\nTop 10 features:")
print(importance.head(10).to_string(index=False))

# Save predictions
test_out = model_df[model_df["year"].isin(test_years)][["year"]].copy()
test_out["actual"] = y_test.values
test_out["predicted"] = test_pred
test_out["error"] = test_out["actual"] - test_out["predicted"]

out_path = os.path.join(models_dir, f"post_covid19_predictions_{min(test_years)}_{max(test_years)}_xgboost.csv")
test_out.to_csv(out_path)
print(f"\nSaved: {out_path}")
print("\nPost-COVID recovery XGBoost occupancy model complete.")
