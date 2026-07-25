import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# TTT&TTC_models/randomforest_model.py - Random Forest for TTC/TTT (raw +
# log-transformed), TriageCategory-enabled dataset.
# Renamed from model/baseline_with_triagecategory/ - TTC/TTT prediction is a
# separate task from model/baseline/ (the no-lag-feature occupancy model),
# so this folder is named TTT&TTC_models/ to avoid the two "baseline" names
# colliding.
#
# Mirrors old_dataset/model/baseline/randomforest_model.py exactly, except
# data_path points at processed_merged_dataset_with_triagecategory.csv
# (new_patient_df). TriageCategory (and its "UNKNOWN" pre-2017 bucket,
# label-encoded in preprocessing.py) is picked up as a feature automatically -
# feature_columns is every column except the excluded target/date ones.
#
# CAVEAT: new_patient_df is an independently regenerated synthetic run, not
# old_patient_df + a TriageCategory column (see data.py section 2 / features.py
# header). A performance difference against old_dataset/model/baseline/
# reflects the whole regeneration, not a clean ablation of TriageCategory
# alone - treat this as a separate run to compare, not a controlled A/B test.

plot_dir = os.path.join(project_root, "plots/model/TTT&TTC_models", "randomforest")
data_path = os.path.join(project_root, "data", "processed", "processed_merged_dataset_with_triagecategory.csv")

processed_df = pd.read_csv(data_path, parse_dates=["DATE", "date"])

model_results = []

def run_random_forest_analysis(df, target, drop_columns=None):
    print("\n===================================")
    print(f"Running Random Forest for: {target}")
    print("===================================")

    exclude_cols = ["TTC_minutes", "TTT_minutes", "log_TTC_minutes", "log_TTT_minutes", "DATE", "date"]
    if drop_columns:
        exclude_cols.extend(drop_columns)

    feature_columns = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_columns]
    y = df[target]
    print(f"\nNumber of Features: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("\nTrain/Test Split Completed")

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Model...")
    model.fit(X_train, y_train)
    print("Model Training Completed")

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print("\nModel Performance")
    print(f"MAE: {mae:.4f}")
    print(f"R² Score: {r2:.4f}")

    model_results.append({"Target": target, "Model": "Random Forest", "MAE": round(mae, 4), "R2 Score": round(r2, 4)})

    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    }).sort_values(by="Importance", ascending=False)

    print("\nTop 10 Important Features")
    print(feature_importance.head(10))

    plt.figure(figsize=(12, 8))
    sns.barplot(data=feature_importance.head(10), x="Importance", y="Feature")
    plt.title(f"Top 10 Feature Importance for {target}")
    save_plot(plot_dir, f"{target}_feature_importance.png")

    return model, feature_importance

# MODEL 1: TTC
ttc_model, ttc_importance = run_random_forest_analysis(processed_df, target="TTC_minutes")

# MODEL 2: TTT
ttt_model, ttt_importance = run_random_forest_analysis(processed_df, target="TTT_minutes")

# MODEL 3: Log TTC
log_ttc_model, log_ttc_importance = run_random_forest_analysis(processed_df, target="log_TTC_minutes")

# MODEL 4: Log TTT
log_ttt_model, log_ttt_importance = run_random_forest_analysis(processed_df, target="log_TTT_minutes")

results_df = pd.DataFrame(model_results)
print("\n===================================")
print("MODEL COMPARISON TABLE")
print("===================================")
print(results_df)
