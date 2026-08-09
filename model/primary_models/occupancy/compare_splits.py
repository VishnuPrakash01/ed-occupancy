import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils import save_plot

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# primary_models/occupancy/compare_splits.py
#
# Three-way comparison of the FULL occupancy model (with lag/rolling
# features - see model/_data.py (shared)) across the three time splits used
# elsewhere in this project:
#
#   PRIMARY     train 2014-2022 / val 2023 / test 2024   (model/primary_models/occupancy/)
#   COVID-19    train 2014-2018 / val 2019 / test 2020    (model/primary_models/covid19/)
#   post-COVID  train 2014-2018 / val 2019 / test 2022-2024 (model/primary_models/post_covid19/)
#
# Run primary_models/occupancy/xgboost_model.py, primary_models/occupancy/randomforest_model.py,
# primary_models/covid19/xgboost_model.py, primary_models/covid19/randomforest_model.py,
# primary_models/post_covid19/xgboost_model.py, and primary_models/post_covid19/randomforest_model.py
# FIRST - this script only reads their saved prediction CSVs from
# data/models/ and recomputes MAE/RMSE/R2 from the actual/predicted
# columns, it does not retrain anything itself.
#
# Purpose: this is the lag/rolling-feature counterpart to
# model/baseline/compare_splits.py. The baseline (no-lag) version showed
# Test R2 collapsing to strongly negative on the COVID-19 split (RF -1.32,
# XGBoost -2.94) because a context-only model has no way to track a sudden
# occupancy regime shift. This script checks whether lag/rolling history
# rescues that collapse - i.e. whether the full model can "notice" the
# occupancy level has changed and adapt, where the baseline could not.

models_dir = project_root / "data" / "models" / "occupancy"
covid19_dir = project_root / "data" / "models" / "covid19"
post_covid19_dir = project_root / "data" / "models" / "post_covid19"
baseline_dir = project_root / "data" / "models" / "baseline"
plot_dir = project_root / "plots" / "primary_models" / "occupancy" / "compare_splits"

# Each entry's source folder mirrors where that script's own models_dir
# points (data/models/<folder> per model/<folder>/), since this script
# pulls predictions written by four different training scripts.
pred_files = {
    ("PRIMARY (test 2024)", "XGBoost"):       (models_dir, "occupancy_predictions_2024_xgboost_all_data.csv"),
    ("PRIMARY (test 2024)", "Random Forest"): (models_dir, "occupancy_predictions_2024_randomforest_all_data.csv"),
    ("COVID-19 (test 2020)", "XGBoost"):       (covid19_dir, "covid19_predictions_2020_xgboost.csv"),
    ("COVID-19 (test 2020)", "Random Forest"): (covid19_dir, "covid19_predictions_2020_randomforest.csv"),
    ("post-COVID (test 2022-24)", "XGBoost"):       (post_covid19_dir, "post_covid19_predictions_2022_2024_xgboost.csv"),
    ("post-COVID (test 2022-24)", "Random Forest"): (post_covid19_dir, "post_covid19_predictions_2022_2024_randomforest.csv"),
}

rows = []
missing = []
for (split_label, model_label), (src_dir, filename) in pred_files.items():
    path = src_dir / filename
    if not path.exists():
        missing.append(path)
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
        print(f"  - {m}")
    print("  (If you ran primary_models/occupancy/xgboost_model.py or randomforest_model.py with "
          "EXCLUDE_MISMATCHES=True, the filename will end in _no_mismatches instead "
          "of _all_data - rename it or re-run without that env var set.)")

if not rows:
    print("\nNo prediction files found yet - nothing to compare. Run the six "
          "full-model training scripts (primary_models/occupancy/, primary_models/covid19/, primary_models/post_covid19/) first "
          "(or via main.py).")
    sys.exit(0)

compare_df = pd.DataFrame(rows)
split_order = ["PRIMARY (test 2024)", "COVID-19 (test 2020)", "post-COVID (test 2022-24)"]
compare_df["Split"] = pd.Categorical(compare_df["Split"], categories=split_order, ordered=True)
compare_df = compare_df.sort_values(["Split", "Model"]).reset_index(drop=True)

print(f"\n{'='*70}")
print("FULL MODEL (with lag/rolling) — Test-set comparison across all three splits")
print(f"{'='*70}")
print(compare_df.to_string(index=False))

out_path = models_dir / "occupancy_all_splits_comparison.csv"
compare_df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# Head-to-head against the baseline (no-lag) 3-way comparison, if it exists,
# so the "does lag/rolling rescue the COVID-19 collapse?" question can be
# read straight off one table.
baseline_compare_path = baseline_dir / "baseline_all_splits_comparison.csv"
if baseline_compare_path.exists():
    baseline_compare_df = pd.read_csv(baseline_compare_path)
    merged = compare_df.merge(
        baseline_compare_df[["Split", "Model", "R2"]],
        on=["Split", "Model"], how="left", suffixes=("_full", "_baseline"),
    )
    merged = merged.rename(columns={"R2_full": "R2 (full, with lag)", "R2_baseline": "R2 (baseline, no lag)"})
    merged["R2 gap (full - baseline)"] = (merged["R2 (full, with lag)"] - merged["R2 (baseline, no lag)"]).round(4)
    print(f"\n{'='*70}")
    print("FULL vs BASELINE — R2 gap by split (value of lag/rolling features)")
    print(f"{'='*70}")
    print(merged[["Split", "Model", "R2 (baseline, no lag)", "R2 (full, with lag)", "R2 gap (full - baseline)"]].to_string(index=False))
    gap_out_path = models_dir / "full_vs_baseline_r2_gap.csv"
    merged.to_csv(gap_out_path, index=False)
    print(f"\nSaved: {gap_out_path}")
else:
    print(f"\n[Note] {baseline_compare_path} not found - run model/baseline/compare_splits.py "
          f"too if you want the full-vs-baseline R2 gap table.")

# Grouped bar chart: Test R2 by split, grouped by model
if len(compare_df) > 1:
    pivot = compare_df.pivot(index="Split", columns="Model", values="R2").reindex(split_order)
    pivot = pivot.dropna(how="all")

    ax = pivot.plot(kind="bar", figsize=(10, 6), color=["#4a6fa5", "#e67e22"])
    plt.ylabel("Test R²")
    plt.title("Full model (with lag/rolling) — Test R² by Split")
    plt.xticks(rotation=15, ha="right")
    r2_min = min(0, pivot.min().min())
    r2_max = max(1.0, pivot.max().max())
    r2_pad = 0.12 * (r2_max - r2_min)
    plt.ylim(r2_min - r2_pad, r2_max + r2_pad)
    plt.axhline(0, color="black", linewidth=0.8)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)
    plt.legend(title="Model")
    plt.tight_layout()
    save_plot(plot_dir, "test_r2_by_split.png")

    # Same for MAE
    pivot_mae = compare_df.pivot(index="Split", columns="Model", values="MAE").reindex(split_order)
    pivot_mae = pivot_mae.dropna(how="all")
    ax2 = pivot_mae.plot(kind="bar", figsize=(10, 6), color=["#4a6fa5", "#e67e22"])
    plt.ylabel("Test MAE (patients)")
    plt.title("Full model (with lag/rolling) — Test MAE by Split")
    plt.xticks(rotation=15, ha="right")
    for container in ax2.containers:
        ax2.bar_label(container, fmt="%.2f")
    plt.legend(title="Model")
    plt.tight_layout()
    save_plot(plot_dir, "test_mae_by_split.png")
else:
    print("\n[Note] Only one split/model combination found - need at least two "
          "to plot a comparison chart. Run the remaining full-model scripts.")

print("\nFull-model split comparison complete.")
