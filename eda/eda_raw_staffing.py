import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot, save_table_as_image, section, subsection, missing_report

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# eda_raw_staffing.py - real rota staffing data, Jul 2024 - Jan 2025

plot_dir = os.path.join(project_root, "plots", "eda", "raw_staffing")
data_path = os.path.join(project_root, "data", "raw", "staff_coverage_daily_aggregates.csv")

df = pd.read_csv(data_path, parse_dates=["date"])
df["day_of_week"] = df["date"].dt.day_name()

staffing_cols = ["unique_staff_working", "staff_hours", "avg_concurrent"]
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# 1. basic summary
section("REAL ROTA STAFFING DATA — SUMMARY")
print(f"Rows: {df.shape[0]:,}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

subsection("Missing Values")
missing = missing_report(df)
print(missing if not missing.empty else "None")

subsection("Duplicates")
print(f"Duplicate rows: {df.duplicated().sum():,}")

subsection("Numeric Summary")
print(df[staffing_cols].describe().T.round(2))

# 2. day of week average baseline
subsection("Day-of-Week Average Baseline")
dow_avg = df.groupby("day_of_week")[staffing_cols].mean().reindex(dow_order).round(2)
print(dow_avg)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col in zip(axes, staffing_cols):
    sns.barplot(x=dow_avg.index, y=dow_avg[col], color="steelblue", ax=ax)
    ax.set_title(f"{col} by Day of Week")
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
save_plot(plot_dir, "01_dow_baseline.png")

save_table_as_image(dow_avg, plot_dir, "01_dow_baseline_table.png",
                     title="Day-of-Week Staffing Baseline")

print("\nReal rota staffing EDA complete.")
