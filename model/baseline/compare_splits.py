import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils import save_plot

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# baseline/compare_splits.py
#
# Three-way comparison of the no-lag/no-rolling baseline model (calendar,
# arrivals, TriageCategory arrival-mix, staffing only - no lag_*/roll_*
# history of the target) across the three time splits used elsewhere in
# this project:
#
#   PRIMARY     train 2014-2022 / val 2023 / test 2024
#   COVID-19    train 2014-2018 / val 2019 / test 2020
#   post-COVID  train 2014-2018 / val 2019 / test 2022-2024
#
# Run primary_models/occupancy/xgboost_model.py, primary_models/occupancy/randomforest_model.py,
# primary_models/covid19/xgboost_model.py, primary_models/covid19/randomforest_model.py,
# primary_models/post_covid19/xgboost_model.py, and primary_models/post_covid19/randomforest_model.py
# (all subfolders of this one) FIRST - this script only reads their saved
# prediction CSVs from data/models/ and recomputes MAE/RMSE/R2 from the
# actual/predicted columns, it does not retrain anything itself.
#
# Purpose: see in one place how far the "context only" ceiling seen on the
# PRIMARY split (Test R2 ~0.45-0.49) shifts once the model is evaluated
# against the COVID-19 shock itself versus the post-pandemic recovery
# period - i.e. whether removing lag/rolling features costs more, less, or
# about the same across a normal year gap vs a genuine demand-regime change.

models_dir = project_root / "data" / "models" / "baseline"
plot_dir = project_root / "plots" / "baseline" / "compare_splits"

pred_files = {
    ("PRIMARY (test 2024)", "XGBoost"):       "baseline_predictions_2024_xgboost.csv",
    ("PRIMARY (test 2024)", "Random Forest"): "baseline_predictions_2024_randomforest.csv",
    ("COVID-19 (test 2020)", "XGBoost"):       "baseline_predictions_2020_xgboost_covid19.csv",
    ("COVID-19 (test 2020)", "Random Forest"): "baseline_predictions_2020_randomforest_covid19.csv",
    ("post-COVID (test 2022-24)", "XGBoost"):       "baseline_predictions_2022_2024_xgboost_postcovid19.csv",
    ("post-COVID (test 2022-24)", "Random Forest"): "baseline_predictions_2022_2024_randomforest_postcovid19.csv",
}

rows = []
missing = []
for (split_label, model_label), filename in pred_files.items():
    path = models_dir / filename
    if not path.exists():
        missing.append(filename)
        continue
    df = pd.read_csv(path, index_col=0)
    mae = mean_absolute_error(df["actual"], df["predicted"])
    rmse = mean_squared_error(df["actual"], df["predicted"]) ** 0.5
    r2 = r2_score(df["actual"], df["predicted"])
    rows.append({
        "Split": split_label,
        "Model": model_label,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "n_hours": len(df),
    })

if missing:
    print("WARNING: some prediction files were not found (run the corresponding training script first):")
    for m in missing:
        print(f"  - {models_dir / m}")

if not rows:
    print("\nNo prediction files found yet - nothing to compare. Run the six "
          "baseline training scripts in primary_models/occupancy/, primary_models/covid19/, and primary_models/post_covid19/ "
          "first (or via main.py).")
    sys.exit(0)

compare_df = pd.DataFrame(rows)
split_order = ["PRIMARY (test 2024)", "COVID-19 (test 2020)", "post-COVID (test 2022-24)"]
compare_df["Split"] = pd.Categorical(compare_df["Split"], categories=split_order, ordered=True)
compare_df = compare_df.sort_values(["Split", "Model"]).reset_index(drop=True)

print(f"\n{'='*70}")
print("BASELINE (no lag/rolling) — Test-set comparison across all three splits")
print(f"{'='*70}")
print(compare_df.to_string(index=False))

out_path = models_dir / "baseline_all_splits_comparison.csv"
compare_df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# Grouped bar chart: Test R2 by split, grouped by model
if len(compare_df) > 1:
    pivot = compare_df.pivot(index="Split", columns="Model", values="R2").reindex(split_order)
    pivot = pivot.dropna(how="all")

    ax = pivot.plot(kind="bar", figsize=(10, 6), color=["#4a6fa5", "#e67e22"])
    plt.ylabel("Test R²")
    plt.title("Baseline (no lag/rolling) — Test R² by Split")
    plt.xticks(rotation=15, ha="right")
    r2_min = min(0, pivot.min().min())
    r2_max = max(1.0, pivot.max().max())
    r2_pad = 0.12 * (r2_max - r2_min)
    plt.ylim(r2_min - r2_pad, r2_max + r2_pad)
    plt.axhline(0, color="black", linewidth=0.8)
    for container in ax.containers:
        # label_type="edge" (default) places the label just outside the bar
        # tip - above for positive bars, below for negative ones - so it
        # works for both without extra handling.
        ax.bar_label(container, fmt="%.3f", padding=3)
    plt.legend(title="Model")
    plt.tight_layout()
    save_plot(plot_dir, "test_r2_by_split.png")

    # Same for MAE
    pivot_mae = compare_df.pivot(index="Split", columns="Model", values="MAE").reindex(split_order)
    pivot_mae = pivot_mae.dropna(how="all")
    ax2 = pivot_mae.plot(kind="bar", figsize=(10, 6), color=["#4a6fa5", "#e67e22"])
    plt.ylabel("Test MAE (patients)")
    plt.title("Baseline (no lag/rolling) — Test MAE by Split")
    plt.xticks(rotation=15, ha="right")
    for container in ax2.containers:
        ax2.bar_label(container, fmt="%.2f")
    plt.legend(title="Model")
    plt.tight_layout()
    save_plot(plot_dir, "test_mae_by_split.png")
else:
    print("\n[Note] Only one split/model combination found - need at least two "
          "to plot a comparison chart. Run the remaining baseline scripts.")

print("\nBaseline split comparison complete.")
