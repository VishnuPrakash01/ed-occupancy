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
import joblib
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

# primary_models/lasso/lasso_model_topfeatures.py
#
# Follow-up requested by Alison O'Connor (meeting, 2 Aug 2026): re-run Lasso
# restricted to the features XGBoost identifies as most valuable. The
# importance threshold is applied uniformly to every feature, including
# lag_*/roll_* history features - no feature is exempt, so this also tests
# whether any individual lag/rolling feature (e.g. lag_2h, roll_std_24h)
# fails to clear the same bar as everything else, rather than assuming
# lag/roll history is automatically worth keeping in full.
#
# "Most valuable per XGBoost" is read off
# data/models/primary_models/occupancy/occupancy_rashomon_importance_matrix.csv - the mean
# feature_importances_ across all 16 models in the Rashomon set built in
# primary_models/occupancy/hyperparameter_sweep.py, rather than a single XGBoost fit, so the
# selection is not sensitive to one particular (depth, n_estimators) choice.
#
# Selection rule (applied programmatically below, not hand-picked):
#   - every column, lag/roll included, is kept only if its mean Rashomon
#     importance exceeds IMPORTANCE_THRESHOLD.
#
# Same PRIMARY split, same standardisation + alpha-sweep procedure as
# primary_models/lasso/lasso_model.py, so the only thing that changes between the two
# scripts is the feature set - this isolates the effect of dropping
# low-importance features, judged on the same terms across the whole
# feature set.
#
# Time-based split: Train 2014-2022, Val 2023, Test 2024.

IMPORTANCE_THRESHOLD = 0.01  # mean Rashomon importance; see selection rule above

plot_dir = project_root / "plots" / "primary_models" / "lasso" / "topfeatures"
data_path = project_root / "data" / "processed" / "processed_hourly_occupancy_with_triagecategory.csv"
models_dir = project_root / "data" / "models" / "lasso"
importance_path = project_root / "data" / "models" / "occupancy" / "occupancy_rashomon_importance_matrix.csv"
models_dir.mkdir(parents=True, exist_ok=True)
predict_hours_ahead = 1

train_years = range(2014, 2023)
val_years = [2023]
test_years = [2024]

alphas = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

model_df, feature_cols = load_hourly(data_path, predict_hours_ahead)

# --- Feature selection: importance threshold applied to ALL features ---
importance_df = pd.read_csv(importance_path)
importance_df["mean_importance"] = importance_df.drop(columns=["Feature"]).mean(axis=1)
importance_lookup = dict(zip(importance_df["Feature"], importance_df["mean_importance"]))

lag_roll_cols = [c for c in feature_cols if c.startswith("lag_") or c.startswith("roll_")]

selected_features = [c for c in feature_cols if importance_lookup.get(c, 0.0) > IMPORTANCE_THRESHOLD]
dropped_features = [c for c in feature_cols if c not in selected_features]

lag_roll_kept = [c for c in lag_roll_cols if c in selected_features]
lag_roll_dropped = [c for c in lag_roll_cols if c in dropped_features]
kept_other = [c for c in selected_features if c not in lag_roll_cols]
dropped_other = [c for c in dropped_features if c not in lag_roll_cols]

print(f"\n{'='*60}")
print("FEATURE SELECTION (importance threshold applied to ALL features, no lag/roll exemption)")
print(f"{'='*60}")
print(f"Lag/roll features kept ({len(lag_roll_kept)}/{len(lag_roll_cols)}):")
for c in lag_roll_kept:
    print(f"  {c:30s} mean_importance={importance_lookup.get(c, 0.0):.5f}")
print(f"Lag/roll features DROPPED despite being lag/roll ({len(lag_roll_dropped)}/{len(lag_roll_cols)}):")
for c in lag_roll_dropped:
    print(f"  {c:30s} mean_importance={importance_lookup.get(c, 0.0):.5f}")
print(f"\nOther features kept (mean importance > {IMPORTANCE_THRESHOLD}):")
for c in kept_other:
    print(f"  {c:30s} mean_importance={importance_lookup.get(c, 0.0):.5f}")
print(f"\nOther features dropped (mean importance <= {IMPORTANCE_THRESHOLD}):")
for c in dropped_other:
    print(f"  {c:30s} mean_importance={importance_lookup.get(c, 0.0):.5f}")
print(f"\nSelected feature set: {len(selected_features)} / {len(feature_cols)} original features")

X_train, y_train, X_val, y_val, X_test, y_test = time_split(model_df, selected_features, train_years, val_years, test_years)

# Standardise features (fit on Train only, applied to Val/Test unchanged -
# same leakage discipline as everywhere else in this pipeline).
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=selected_features, index=X_train.index)
X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=selected_features, index=X_val.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=selected_features, index=X_test.index)

print(f"\nSweeping Lasso alpha over {alphas} (selecting by Val R2, top-features subset)...")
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
    print(f"  alpha={alpha}: {n_nonzero}/{len(selected_features)} nonzero coefficients")

alpha_df = pd.DataFrame(alpha_results)[["alpha", "MAE", "RMSE", "R2", "n_nonzero_coefs"]]
print(f"\n{'='*60}")
print("ALPHA SWEEP (selected by Val R2, top-features subset)")
print(f"{'='*60}")
print(alpha_df.to_string(index=False))

best_alpha = alpha_df.loc[alpha_df["R2"].idxmax(), "alpha"]
best_model = models_by_alpha[best_alpha]
print(f"\nSelected alpha = {best_alpha} (best Val R2 = {alpha_df['R2'].max():.4f})")

# Plot: Val R2 vs alpha (log scale)
plt.figure(figsize=(8, 5))
plt.plot(alpha_df["alpha"], alpha_df["R2"], marker="o")
plt.xscale("log")
plt.xlabel("alpha (log scale)")
plt.ylabel("Val R²")
plt.title("Lasso alpha selection — Val R² vs alpha (top XGBoost features + lag/roll)")
plt.axvline(best_alpha, color="red", linestyle="--", alpha=0.6, label=f"selected alpha={best_alpha}")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "alpha_selection_val_r2.png")

# Final evaluation with the selected alpha, all three splits
results = []
for name, X, y in [("Train", X_train_scaled, y_train), ("Val", X_val_scaled, y_val), ("Test", X_test_scaled, y_test)]:
    pred = np.clip(best_model.predict(X), 0, None)
    results.append(evaluate(name, y, pred))

results_df = pd.DataFrame(results)
print(f"\n{'='*50}")
print(f"MODEL COMPARISON (Lasso, top-features subset, alpha={best_alpha})")
print(f"{'='*50}")
print(results_df.to_string(index=False))

n_nonzero = int(np.sum(best_model.coef_ != 0))
print(f"\nSparsity: {n_nonzero} / {len(selected_features)} selected features have nonzero coefficients")

# Actual vs Predicted - test set (first 30 days)
test_pred = np.clip(best_model.predict(X_test_scaled), 0, None)
test_actual = y_test.values
n_plot = min(30 * 24, len(test_actual))

plt.figure(figsize=(16, 5))
plt.plot(test_actual[:n_plot], label="Actual", alpha=0.8, linewidth=1)
plt.plot(test_pred[:n_plot], label=f"Predicted (t+{predict_hours_ahead}h)", alpha=0.8, linewidth=1, linestyle="--")
plt.title(f"ED Occupancy (Lasso, top-features subset, alpha={best_alpha}): Actual vs Predicted (first 30 days, {max(test_years)})")
plt.xlabel("Hours")
plt.ylabel("Patients Present")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "actual_vs_predicted_30d.png")

# Coefficients
coefs = pd.DataFrame({
    "Feature": selected_features,
    "Coefficient": best_model.coef_,
}).sort_values("Coefficient", key=lambda s: s.abs(), ascending=False)
nonzero_coefs = coefs[coefs["Coefficient"] != 0]

print(f"\nAll nonzero coefficients (standardised features, sorted by |coefficient|):")
print(nonzero_coefs.to_string(index=False))

plt.figure(figsize=(10, max(4, 0.4 * len(nonzero_coefs))))
ax = plt.gca()
colors = ["#4a6fa5" if c >= 0 else "#c0392b" for c in nonzero_coefs["Coefficient"]]
bars = ax.barh(nonzero_coefs["Feature"], nonzero_coefs["Coefficient"], color=colors)
ax.invert_yaxis()
ax.bar_label(bars, fmt="%.2f", padding=3)
coef_max = nonzero_coefs["Coefficient"].abs().max()
ax.set_xlim(-coef_max * 1.2, coef_max * 1.2)
plt.xlabel("Coefficient")
plt.title(f"Lasso Coefficients, top-features subset (alpha={best_alpha}) — {len(nonzero_coefs)}/{len(selected_features)} nonzero")
plt.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
save_plot(plot_dir, "coefficients.png")

# Save predictions
test_out = model_df[model_df["year"].isin(test_years)][["year"]].copy()
test_out["actual"] = y_test.values
test_out["predicted"] = test_pred
test_out["error"] = test_out["actual"] - test_out["predicted"]

out_path = models_dir / f"lasso_topfeatures_predictions_{max(test_years)}.csv"
test_out.to_csv(out_path)
print(f"\nSaved: {out_path}")

# Persist model + scaler + coefficients + meta
model_path = models_dir / "lasso_topfeatures_model.joblib"
joblib.dump(best_model, model_path)
scaler_path = models_dir / "lasso_topfeatures_scaler.joblib"
joblib.dump(scaler, scaler_path)

alpha_sweep_path = models_dir / "lasso_topfeatures_alpha_sweep.csv"
alpha_df.to_csv(alpha_sweep_path, index=False)

coefs_path = models_dir / "lasso_topfeatures_coefficients.csv"
coefs.to_csv(coefs_path, index=False)

# Comparison against the full 25-feature Lasso (lasso_model.py), if it has
# already been run and saved its meta.json.
full_meta_path = models_dir / "lasso_model_meta.json"
comparison = None
if full_meta_path.exists():
    with open(full_meta_path) as f:
        full_meta = json.load(f)
    comparison = {
        "full_25_feature_test_R2": full_meta.get("test_R2"),
        "topfeatures_test_R2": round(float(results_df.loc[results_df["split"] == "Test", "R2"].iloc[0]), 4),
        "full_25_feature_test_MAE": full_meta.get("test_MAE"),
        "topfeatures_test_MAE": round(float(results_df.loc[results_df["split"] == "Test", "MAE"].iloc[0]), 3),
    }
    print(f"\n{'='*50}")
    print("COMPARISON vs full 25-feature Lasso (lasso_model.py)")
    print(f"{'='*50}")
    for k, v in comparison.items():
        print(f"  {k}: {v}")

meta_path = models_dir / "lasso_topfeatures_model_meta.json"
with open(meta_path, "w") as f:
    json.dump({
        "feature_cols": selected_features, "n_features": len(selected_features),
        "n_features_full": len(feature_cols),
        "lag_roll_cols_kept": lag_roll_kept,
        "lag_roll_cols_dropped": lag_roll_dropped,
        "other_cols_kept": kept_other,
        "other_cols_dropped": dropped_other,
        "importance_threshold": IMPORTANCE_THRESHOLD,
        "no_lag_roll_exemption": True,
        "importance_source": "data/models/primary_models/occupancy/occupancy_rashomon_importance_matrix.csv (mean over 16 Rashomon models)",
        "predict_hours_ahead": predict_hours_ahead,
        "ed_capacity": 57, "test_years": list(test_years),
        "alpha": best_alpha, "n_nonzero_coefs": n_nonzero,
        "test_R2": round(float(results_df.loc[results_df['split'] == 'Test', 'R2'].iloc[0]), 4),
        "test_MAE": round(float(results_df.loc[results_df['split'] == 'Test', 'MAE'].iloc[0]), 3),
        "test_RMSE": round(float(results_df.loc[results_df['split'] == 'Test', 'RMSE'].iloc[0]), 3),
        "comparison_vs_full_lasso": comparison,
    }, f, indent=2)

print(f"Saved model: {model_path}")
print(f"Saved scaler: {scaler_path}")
print(f"Saved alpha sweep: {alpha_sweep_path}")
print(f"Saved coefficients: {coefs_path}")
print(f"Saved metadata: {meta_path}")

print("\nLasso (top XGBoost features + lag/roll) model complete.")
