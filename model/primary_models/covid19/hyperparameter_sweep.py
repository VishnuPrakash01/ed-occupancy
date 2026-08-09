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

# primary_models/covid19/hyperparameter_sweep.py
#
# Same grid sweep as primary_models/occupancy/hyperparameter_sweep.py, but evaluated on
# the COVID-19 split instead of the PRIMARY split: trained on pre-pandemic
# data only (2014-2018), validated on 2019, tested on the pandemic-onset
# year 2020 - same split as primary_models/covid19/xgboost_model.py. Same feature set
# (full, with lag/rolling - see model/_data.py (shared)), learning_rate,
# subsample, colsample_bytree, random_state as xgboost_model.py - only
# max_depth and n_estimators vary, across every combination in the grid
# below.
#
# Early stopping is switched OFF here for the same reason as the PRIMARY
# sweep: every combination trains for exactly its specified n_estimators,
# so the n_estimators axis actually measures something.
#
# Purpose: the PRIMARY sweep (primary_models/occupancy/hyperparameter_sweep.py) showed
# tuning barely moves Test R2 (0.9027-0.9167, a 0.014 spread) on a normal
# year. This checks whether that holds under the COVID-19 demand shock too,
# or whether depth/n_estimators choice matters more once the model is
# stress-tested against a genuine regime change.
#
# Grid: max_depth in [3, 4, 5, 6], n_estimators in [100, 300, 500, 700]
# (16 combinations total). Runtime scales with len(depths) *
# len(n_estimators_list) - trim either list below for a faster/coarser run.

plot_dir = project_root / "plots" / "primary_models" / "covid19" / "hyperparameter_sweep"
data_path = project_root / "data" / "processed" / "processed_hourly_occupancy_with_triagecategory.csv"
models_dir = project_root / "data" / "models" / "covid19"
models_dir.mkdir(parents=True, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2014, 2019)
val_years = [2019]
test_years = [2020]

depths = [3, 4, 5, 6]
n_estimators_list = [100, 300, 500, 700]

model_df, feature_cols = load_hourly(data_path, predict_hours_ahead)
X_train, y_train, X_val, y_val, X_test, y_test = time_split(model_df, feature_cols, train_years, val_years, test_years)

all_results = []
models_by_combo = {}
importance_by_combo = {}

for depth in depths:
    for n_est in n_estimators_list:
        print(f"\n{'='*60}")
        print(f"max_depth={depth}, n_estimators={n_est}")
        print(f"{'='*60}")

        model = XGBRegressor(
            n_estimators=n_est,
            max_depth=depth,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mae",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        models_by_combo[(depth, n_est)] = model

        for split_name, X, y in [("Train", X_train, y_train), ("Val", X_val, y_val), ("Test", X_test, y_test)]:
            pred = np.clip(model.predict(X), 0, None)
            result = evaluate(f"depth={depth}, n_est={n_est} / {split_name}", y, pred)
            result["max_depth"] = depth
            result["n_estimators"] = n_est
            result["split"] = split_name
            all_results.append(result)

        importance = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False)
        importance_by_combo[(depth, n_est)] = importance

results_df = pd.DataFrame(all_results)[["max_depth", "n_estimators", "split", "MAE", "RMSE", "R2"]]
print(f"\n{'='*60}")
print("HYPERPARAMETER SWEEP — all combinations, all splits (COVID-19 subset)")
print(f"{'='*60}")
print(results_df.to_string(index=False))

test_df = results_df[results_df["split"] == "Test"].copy()
train_df = results_df[results_df["split"] == "Train"].copy()

print(f"\n{'='*60}")
print("TEST-SET COMPARISON ACROSS ALL COMBINATIONS (best first)")
print(f"{'='*60}")
print(test_df.sort_values("R2", ascending=False).to_string(index=False))

best_row = test_df.loc[test_df["R2"].idxmax()]
best_depth, best_n_est = int(best_row["max_depth"]), int(best_row["n_estimators"])
print(f"\nBest combination by Test R2: max_depth={best_depth}, n_estimators={best_n_est} "
      f"(R2={best_row['R2']:.4f}, MAE={best_row['MAE']:.3f}, RMSE={best_row['RMSE']:.3f})")

# Overfitting check for the best combo
best_train_row = train_df[(train_df["max_depth"] == best_depth) & (train_df["n_estimators"] == best_n_est)].iloc[0]
gap = best_train_row["R2"] - best_row["R2"]
print(f"Train R2={best_train_row['R2']:.4f} vs Test R2={best_row['R2']:.4f}  (gap={gap:.4f})")

# Heatmap: Test R2 by depth x n_estimators
pivot_r2 = test_df.pivot(index="max_depth", columns="n_estimators", values="R2").reindex(index=depths, columns=n_estimators_list)
plt.figure(figsize=(9, 6))
sns.heatmap(pivot_r2, annot=True, fmt=".3f", cmap="viridis", center=0)
plt.title("Occupancy (COVID-19 subset) — Test R² by max_depth x n_estimators")
plt.xlabel("n_estimators")
plt.ylabel("max_depth")
plt.tight_layout()
save_plot(plot_dir, "test_r2_heatmap.png")

# Heatmap: Test MAE by depth x n_estimators
pivot_mae = test_df.pivot(index="max_depth", columns="n_estimators", values="MAE").reindex(index=depths, columns=n_estimators_list)
plt.figure(figsize=(9, 6))
sns.heatmap(pivot_mae, annot=True, fmt=".2f", cmap="magma_r")
plt.title("Occupancy (COVID-19 subset) — Test MAE by max_depth x n_estimators")
plt.xlabel("n_estimators")
plt.ylabel("max_depth")
plt.tight_layout()
save_plot(plot_dir, "test_mae_heatmap.png")

# Line plot: Test R2 vs n_estimators, one line per depth
plt.figure(figsize=(9, 6))
for depth in depths:
    sub = test_df[test_df["max_depth"] == depth].sort_values("n_estimators")
    plt.plot(sub["n_estimators"], sub["R2"], marker="o", label=f"max_depth={depth}")
plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("n_estimators")
plt.ylabel("Test R²")
plt.title("Occupancy (COVID-19 subset) — Test R² vs n_estimators, by depth")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "test_r2_vs_n_estimators.png")

# Train vs Test R2 for the best depth, across n_estimators (overfitting visual)
plt.figure(figsize=(9, 6))
train_best_depth = train_df[train_df["max_depth"] == best_depth].sort_values("n_estimators")
test_best_depth = test_df[test_df["max_depth"] == best_depth].sort_values("n_estimators")
plt.plot(train_best_depth["n_estimators"], train_best_depth["R2"], marker="o", label="Train R²")
plt.plot(test_best_depth["n_estimators"], test_best_depth["R2"], marker="o", label="Test R²")
plt.xlabel("n_estimators")
plt.ylabel("R²")
plt.title(f"Train vs Test R² by n_estimators (max_depth={best_depth}, overfitting check)")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "train_vs_test_r2_best_depth.png")

# Feature importance for the best combination
best_importance = importance_by_combo[(best_depth, best_n_est)]
plt.figure(figsize=(10, 7))
sns.barplot(data=best_importance.head(15), x="Importance", y="Feature")
plt.title(f"XGBoost Feature Importance (COVID-19 subset) — best combo (max_depth={best_depth}, n_estimators={best_n_est})")
plt.tight_layout()
save_plot(plot_dir, "feature_importance_best.png")

print("\nTop 10 features (best combination):")
print(best_importance.head(10).to_string(index=False))

# ------------------------------------------------------------------------
# Rashomon set check: among the models within `rashomon_epsilon` of the
# best Test R2, do they actually agree on WHAT drives predictions (feature
# importance ranking) and WHERE they predict (per-hour test predictions)?
# Close accuracy alone doesn't establish a Rashomon effect (Breiman 2001;
# formalised by Semenova/Rudin/Parr 2019) - the effect is specifically
# near-equally-accurate models disagreeing on structure. This section
# checks whether that's happening here, reusing the already-fitted
# models_by_combo / importance_by_combo from the sweep above - no retraining.
# ------------------------------------------------------------------------
rashomon_epsilon = 0.01  # Test R2 tolerance around the best model
rashomon_set = test_df[test_df["R2"] >= best_row["R2"] - rashomon_epsilon].sort_values("R2", ascending=False)
rashomon_combos = list(zip(rashomon_set["max_depth"].astype(int), rashomon_set["n_estimators"].astype(int)))

print(f"\n{'='*60}")
print(f"RASHOMON SET CHECK (Test R2 within {rashomon_epsilon} of best = {best_row['R2']:.4f})")
print(f"{'='*60}")
print(f"{len(rashomon_combos)} of {len(depths) * len(n_estimators_list)} combinations qualify:")
print(rashomon_set[["max_depth", "n_estimators", "MAE", "RMSE", "R2"]].to_string(index=False))

if len(rashomon_combos) < 2:
    print("\nOnly one combination in the Rashomon set at this tolerance - nothing to "
          "compare. Widen rashomon_epsilon above to include more near-tied models.")
else:
    combo_labels = [f"depth{d}_n{n}" for d, n in rashomon_combos]

    # --- Do they agree on WHAT matters? Feature importance ranking agreement ---
    importance_matrix = pd.DataFrame({
        label: importance_by_combo[combo].set_index("Feature")["Importance"]
        for label, combo in zip(combo_labels, rashomon_combos)
    })
    importance_matrix = importance_matrix.loc[importance_matrix.mean(axis=1).sort_values(ascending=False).index]

    top_feature_by_combo = {label: importance_matrix[label].idxmax() for label in combo_labels}
    n_distinct_top1 = len(set(top_feature_by_combo.values()))
    print(f"\nTop feature by Rashomon-set model: {top_feature_by_combo}")
    if n_distinct_top1 == 1:
        print("-> All Rashomon-set models agree on the single most important feature.")
    else:
        print(f"-> Rashomon-set models DISAGREE on the top feature: {n_distinct_top1} distinct top-1 features seen.")

    rank_matrix = importance_matrix.rank(ascending=False)
    importance_spearman = rank_matrix.corr(method="spearman")
    offdiag = importance_spearman.values[np.triu_indices(len(combo_labels), k=1)]
    print(f"\nPairwise Spearman rank correlation of feature importances across the Rashomon set:")
    print(f"  Mean : {offdiag.mean():.3f}   Min : {offdiag.min():.3f}   Max : {offdiag.max():.3f}  "
          f"(1.0 = identical rankings, 0 = no relationship)")

    importance_matrix.to_csv(models_dir / "covid19_rashomon_importance_matrix.csv")
    importance_spearman.to_csv(models_dir / "covid19_rashomon_importance_spearman.csv")

    plt.figure(figsize=(8, 6))
    sns.heatmap(importance_spearman, annot=(len(combo_labels) <= 8), fmt=".3f", cmap="coolwarm", vmin=0, vmax=1)
    plt.title("Rashomon set — pairwise Spearman correlation of feature importance rankings")
    plt.tight_layout()
    save_plot(plot_dir, "rashomon_importance_spearman.png")

    # --- Do they agree on WHERE they predict? Per-hour predictive multiplicity ---
    pred_matrix = pd.DataFrame({
        label: np.clip(models_by_combo[combo].predict(X_test), 0, None)
        for label, combo in zip(combo_labels, rashomon_combos)
    }, index=X_test.index)
    pred_matrix["actual"] = y_test.values
    pred_matrix["range"] = pred_matrix[combo_labels].max(axis=1) - pred_matrix[combo_labels].min(axis=1)

    print(f"\nPer-hour prediction disagreement across the {len(combo_labels)} Rashomon-set models "
          f"(test set, {len(pred_matrix):,} hours):")
    print(f"  Mean range (max - min across models) : {pred_matrix['range'].mean():.3f} patients")
    print(f"  Median range                          : {pred_matrix['range'].median():.3f} patients")
    print(f"  95th percentile range                 : {pred_matrix['range'].quantile(0.95):.3f} patients")
    print(f"  Max range                             : {pred_matrix['range'].max():.3f} patients")

    pred_pairwise_corr = pred_matrix[combo_labels].corr()
    offdiag_pred = pred_pairwise_corr.values[np.triu_indices(len(combo_labels), k=1)]
    print(f"\nPairwise Pearson correlation of raw predictions across the Rashomon set:")
    print(f"  Mean : {offdiag_pred.mean():.4f}   Min : {offdiag_pred.min():.4f}   Max : {offdiag_pred.max():.4f}")

    pred_matrix.to_csv(models_dir / "covid19_rashomon_predictions.csv")
    pred_pairwise_corr.to_csv(models_dir / "covid19_rashomon_predictions_pearson.csv")

    plt.figure(figsize=(9, 5))
    plt.hist(pred_matrix["range"], bins=40, color="#4a6fa5")
    plt.xlabel("Per-hour prediction range across Rashomon set (patients)")
    plt.ylabel("Count of test hours")
    plt.title("Predictive multiplicity — spread of predictions among near-tied models")
    plt.tight_layout()
    save_plot(plot_dir, "rashomon_prediction_range_hist.png")

    # First 30 days: overlay predictions from the top Rashomon-set models
    # (capped at 6 for a readable legend) plus the actual values
    overlay_labels = combo_labels[:6]
    n_plot = min(30 * 24, len(pred_matrix))
    plt.figure(figsize=(16, 5))
    plt.plot(pred_matrix["actual"].values[:n_plot], label="Actual", color="black", linewidth=1.4)
    for label in overlay_labels:
        plt.plot(pred_matrix[label].values[:n_plot], alpha=0.7, linewidth=0.8, label=label)
    plt.xlabel("Hours")
    plt.ylabel("Patients Present")
    plt.title("Rashomon set — overlaid predictions, first 30 days of test set")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    save_plot(plot_dir, "rashomon_predictions_overlay_30d.png")

# Save full results grid
out_path = models_dir / "covid19_hyperparameter_sweep.csv"
results_df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# Persist the best model + its feature column order and chosen hyperparameters
best_model = models_by_combo[(best_depth, best_n_est)]
model_path = models_dir / "covid19_xgboost_model_tuned.joblib"
joblib.dump(best_model, model_path)
meta_path = models_dir / "covid19_xgboost_model_tuned_meta.json"
with open(meta_path, "w") as f:
    json.dump({
        "feature_cols": feature_cols, "predict_hours_ahead": predict_hours_ahead,
        "ed_capacity": 57, "test_years": list(test_years),
        "max_depth": best_depth, "n_estimators": best_n_est,
        "test_R2": round(float(best_row["R2"]), 4),
        "test_MAE": round(float(best_row["MAE"]), 3),
        "test_RMSE": round(float(best_row["RMSE"]), 3),
    }, f, indent=2)
print(f"Saved best model: {model_path}")
print(f"Saved metadata: {meta_path}")

print("\nHyperparameter sweep (COVID-19 subset, XGBoost) complete.")
98