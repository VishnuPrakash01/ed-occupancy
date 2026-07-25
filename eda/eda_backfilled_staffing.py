import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot, section, subsection, missing_report

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# eda_backfilled_staffing.py - full 2014-2024 backfilled staffing series

plot_dir = os.path.join(project_root, "plots", "eda", "backfilled_staffing")
backfilled_path = os.path.join(project_root, "data", "generated", "staff_coverage_backfilled.csv")
real_path = os.path.join(project_root, "data", "raw", "staff_coverage_daily_aggregates.csv")

df = pd.read_csv(backfilled_path, parse_dates=["date"])
real_df = pd.read_csv(real_path, parse_dates=["date"])

# 1. basic summary
section("BACKFILLED STAFFING DATA — SUMMARY")
print(f"Rows: {df.shape[0]:,}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

subsection("Missing Values")
missing = missing_report(df)
print(missing if not missing.empty else "None")

subsection("Numeric Summary")
print(df[["unique_staff_working"]].describe().T.round(2))

# 2. staff distribution (unique_staff_working only)
plt.figure(figsize=(10, 5))
sns.histplot(df["unique_staff_working"], bins=30, kde=True)
plt.title("Distribution of unique_staff_working (2014-2024)")
plt.tight_layout()
save_plot(plot_dir, "01_staffing_distribution.png")

# 3. full decay trend
subsection("Decay Trend, 2014-2024")
yearly = df.groupby("year")["unique_staff_working"].mean().round(2)
print(yearly)
plt.figure(figsize=(11, 5))
plt.plot(yearly.index, yearly.values, marker="o")
plt.title("Mean unique_staff_working by Year (backfilled series)")
plt.xlabel("Year")
plt.ylabel("unique_staff_working")
plt.tight_layout()
save_plot(plot_dir, "02_decay_trend_by_year.png")

# 4. validation: backfilled vs real, unique_staff_working
subsection("Validation: Backfilled vs Real (unique_staff_working)")
overlap = real_df.merge(df[["date", "unique_staff_working"]], on="date",
                         suffixes=("_real", "_backfilled"))
overlap["match"] = overlap["unique_staff_working_real"] == overlap["unique_staff_working_backfilled"]
match_pct = 100 * overlap["match"].mean()
print(f"Rows in overlap: {len(overlap):,}  |  unique_staff_working match: {match_pct:.1f}%")

plt.figure(figsize=(12, 5))
plt.plot(overlap["date"], overlap["unique_staff_working_real"], label="Real rota", marker=".")
plt.plot(overlap["date"], overlap["unique_staff_working_backfilled"], label="Backfilled",
         linestyle="--", marker=".")
plt.title(f"Backfilled vs Real unique_staff_working (match: {match_pct:.1f}%)")
plt.xlabel("Date")
plt.ylabel("unique_staff_working")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "03_backfill_validation_overlay.png")

print("\nBackfilled staffing EDA complete.")
