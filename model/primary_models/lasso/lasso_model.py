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
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

# primary_models/lasso/lasso_model.py
#
# Sparse-model comparison point requested by Alison O'Connor (meeting) to
# reconcile the Literature Review chapter (which argues for sparse
# regressors / shallow decision trees, not XGBoost/Random Forest) with the
# actual modelling work: Lasso is a standard, citable sparse baseline, so
# this script adds it as a third model on the SAME PRIMARY split and
# feature set as primary_models/occupancy/xgboost_model.py / primary_models/occupancy/randomforest_model.py,
# for direct comparison. Kept in its own folder (moved out of primary_models/occupancy/)
# so the Lasso work can be developed further without crowding the
# primary_models/occupancy/ folder.
#
# Lasso is scale-sensitive (the L1 penalty shrinks raw coefficient
# magnitudes, so features on different scales get penalised unevenly) -
# unlike the tree models, features are standardised (zero mean, unit
# variance, fit on Train only) before fitting. alpha (L1 strength) is
# swept on a log grid and selected by Val R2, mirroring how the XGBoost
# scripts use early_stopping_rounds against the validation set rather than
# a fixed hyperparameter.
#
# What "sparse" means here in practice: at higher alpha, Lasso drives
# unimportant coefficients to exactly zero, so the number of nonzero
# coefficients at the selected alpha is itself a direct, reportable
# sparsity measure - the thing the Literature Review's sparse-model
# framing is actually about, unlike XGBoost's feature_importances_ (every
# feature usually gets some nonzero importance, just small).
#
# Time-based split: Train 2014-2022, Val 2023, Test 2024 (same as
# primary_models/occupancy/xgboost_model.py / primary_models/occupancy/randomforest_model.py).

plot_dir = project_root / "plots" / "primary_models" / "lasso"
data_path = project_root / "data" / "processed" / "processed_hourly_occupancy_with_triagecategory.csv"
models_dir = project_root / "data" / "models" / "lasso"
models_dir.mkdir(parents=True, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2014, 2023)
val_years = [2023]
test_years = [2024]

alphas = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

model_df, feature_cols = load_hourly(data_path, predict_hours_ahead)
X_train, y_train, X_val, y_val, X_test, y_test = time_split(model_df, feature_cols, train_years, val_years, test_years)

# Standardise features (fit on Train only, applied to Val/Test unchanged -
# same leakage discipline as everywhere else in this pipeline).
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=feature_cols, index=X_val.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)

print(f"\nSweeping Lasso alpha over {alphas} (selecting by Val R2)...")
alpha_results = []
models_by_alpha = {}

for alpha in alphas:
    model = Lasso(alpha=alpha, max_iter=20000, random_state=42)
    model.fit(X_train_scaled, y_train)
    models_by_alpha[alpha] = model

    val_pred = np.clip(model.predict(X_val_scaled), 0, None)
    result = evaluate(f"alpha={alpha} / Val", y_val, val_pred)
    n_nonzero = int(np.sum(model.coef_ != 0))
    result["alpha"] = alpha
    result["n_nonzero_coefs"] = n_nonzero
    alpha_results.append(result)
    print(f"  alpha={alpha}: {n_nonzero}/{len(feature_cols)} nonzero coefficients")

alpha_df = pd.DataFrame(alpha_results)[["alpha", "MAE", "RMSE", "R2", "n_nonzero_coefs"]]
print(f"\n{'='*60}")
print("ALPHA SWEEP (selected by Val R2)")
print(f"{'='*60}")
print(alpha_df.to_string(index=False))

best_alpha = alpha_df.loc[alpha_df["R2"].idxmax(), "alpha"]
best_model = models_by_alpha[best_alpha]
print(f"\nSelected alpha = {best_alpha} (best Val R2 = {alpha_df['R2'].max():.4f})")

# Plot: Val R2 vs alpha (log scale) - model selection curve
plt.figure(figsize=(8, 5))
plt.plot(alpha_df["alpha"], alpha_df["R2"], marker="o")
plt.xscale("log")
plt.xlabel("alpha (log scale)")
plt.ylabel("Val R²")
plt.title("Lasso alpha selection — Val R² vs alpha")
plt.axvline(best_alpha, color="red", linestyle="--", alpha=0.6, label=f"selected alpha={best_alpha}")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "alpha_selection_val_r2.png")

# Plot: sparsity vs alpha
plt.figure(figsize=(8, 5))
plt.plot(alpha_df["alpha"], alpha_df["n_nonzero_coefs"], marker="o", color="#e67e22")
plt.xscale("log")
plt.xlabel("alpha (log scale)")
plt.ylabel("Nonzero coefficients")
plt.title(f"Lasso sparsity vs alpha (of {len(feature_cols)} total features)")
plt.axvline(best_alpha, color="red", linestyle="--", alpha=0.6, label=f"selected alpha={best_alpha}")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "sparsity_vs_alpha.png")

# Final evaluation with the selected alpha, all three splits
results = []
for name, X, y in [("Train", X_train_scaled, y_train), ("Val", X_val_scaled, y_val), ("Test", X_test_scaled, y_test)]:
    pred = np.clip(best_model.predict(X), 0, None)
    results.append(evaluate(name, y, pred))

results_df = pd.DataFrame(results)
print(f"\n{'='*50}")
print(f"MODEL COMPARISON (Lasso, alpha={best_alpha})")
print(f"{'='*50}")
print(results_df.to_string(index=False))

n_nonzero = int(np.sum(best_model.coef_ != 0))
print(f"\nSparsity: {n_nonzero} / {len(feature_cols)} features have nonzero coefficients "
      f"({100 * n_nonzero / len(feature_cols):.1f}%)")

# Actual vs Predicted - test set (first 30 days)
test_pred = np.clip(best_model.predict(X_test_scaled), 0, None)
test_actual = y_test.values
n_plot = min(30 * 24, len(test_actual))

plt.figure(figsize=(16, 5))
plt.plot(test_actual[:n_plot], label="Actual", alpha=0.8, linewidth=1)
plt.plot(test_pred[:n_plot], label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=1, linestyle="--")
plt.title(f"ED Occupancy (Lasso, alpha={best_alpha}): Actual vs Predicted (first 30 days of test set, {max(test_years)})")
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
plt.title(f"Actual vs Predicted Occupancy - Lasso (Test Set {max(test_years)})")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "scatter_actual_vs_predicted.png")

# Coefficients (the sparse-model analogue of feature importance) - only
# the nonzero ones are operationally meaningful; sign matters here, unlike
# tree-based importances, since Lasso coefficients are directly signed.
coefs = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": best_model.coef_,
}).sort_values("Coefficient", key=lambda s: s.abs(), ascending=False)
nonzero_coefs = coefs[coefs["Coefficient"] != 0]

print(f"\nAll nonzero coefficients (standardised features, sorted by |coefficient|):")
print(nonzero_coefs.to_string(index=False))

plt.figure(figsize=(10, max(4, 0.4 * len(nonzero_coefs))))
ax = plt.gca()
colors = ["#4a6fa5" if c >= 0 else "#c0392b" for c in nonzero_coefs["Coefficient"]]
bars = ax.barh(nonzero_coefs["Feature"], nonzero_coefs["Coefficient"], color=colors)
ax.invert_yaxis()  # largest |coefficient| at the top, matching sns.barplot's default ordering
# Annotate each bar with its exact coefficient value - bar_label places the
# label at the tip of the bar in the bar's own direction, so positive and
# negative coefficients are both handled without extra logic.
ax.bar_label(bars, fmt="%.2f", padding=3)
coef_max = nonzero_coefs["Coefficient"].abs().max()
ax.set_xlim(-coef_max * 1.2, coef_max * 1.2)  # headroom so value labels don't get clipped
plt.xlabel("Coefficient")
plt.title(f"Lasso Coefficients (alpha={best_alpha}) — {len(nonzero_coefs)}/{len(feature_cols)} nonzero — "
          f"t+{predict_hours_ahead}h Occupancy Prediction")
plt.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
save_plot(plot_dir, "coefficients.png")

# Save predictions
test_out = model_df[model_df["year"].isin(test_years)][["year"]].copy()
test_out["actual"] = y_test.values
test_out["predicted"] = test_pred
test_out["error"] = test_out["actual"] - test_out["predicted"]

out_path = models_dir / f"lasso_predictions_{max(test_years)}.csv"
test_out.to_csv(out_path)
print(f"\nSaved: {out_path}")

# Persist model + scaler + coefficients + meta
model_path = models_dir / "lasso_model.joblib"
joblib.dump(best_model, model_path)
scaler_path = models_dir / "lasso_scaler.joblib"
joblib.dump(scaler, scaler_path)

alpha_sweep_path = models_dir / "lasso_alpha_sweep.csv"
alpha_df.to_csv(alpha_sweep_path, index=False)

coefs_path = models_dir / "lasso_coefficients.csv"
coefs.to_csv(coefs_path, index=False)

meta_path = models_dir / "lasso_model_meta.json"
with open(meta_path, "w") as f:
    json.dump({
        "feature_cols": feature_cols, "predict_hours_ahead": predict_hours_ahead,
        "ed_capacity": 57, "test_years": list(test_years),
        "alpha": best_alpha, "n_nonzero_coefs": n_nonzero, "n_features": len(feature_cols),
        "test_R2": round(float(results_df.loc[results_df['split'] == 'Test', 'R2'].iloc[0]), 4),
        "test_MAE": round(float(results_df.loc[results_df['split'] == 'Test', 'MAE'].iloc[0]), 3),
        "test_RMSE": round(float(results_df.loc[results_df['split'] == 'Test', 'RMSE'].iloc[0]), 3),
    }, f, indent=2)

print(f"Saved model: {model_path}")
print(f"Saved scaler: {scaler_path}")
print(f"Saved alpha sweep: {alpha_sweep_path}")
print(f"Saved coefficients: {coefs_path}")
print(f"Saved metadata: {meta_path}")

print("\nLasso model complete.")
