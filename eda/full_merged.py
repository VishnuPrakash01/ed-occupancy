import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils import save_plot, section, subsection, missing_report, decode_label_encoded

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# full_merged.py - cleaned patient + staffing merge (post preprocessing.py)
# Reads the raw patient dataset (with TriageCategory).

plot_dir = project_root / "plots" / "eda" / "full_merged"
data_path = project_root / "data" / "processed" / "processed_merged_dataset_with_triagecategory.csv"
raw_path = project_root / "data" / "raw" / "synthetic_dataset_student_20260713(in).csv"

df = pd.read_csv(data_path, parse_dates=["DATE", "date"])

# preprocessing.py label-encodes categoricals; decode season/day_of_week for plotting
raw_domains = pd.read_csv(raw_path, usecols=["season"], low_memory=False)
dow_domain = ["Friday", "Monday", "Saturday", "Sunday", "Thursday", "Tuesday", "Wednesday"]
df["season"] = decode_label_encoded(df["season"], raw_domains["season"].dropna().unique())
df["day_of_week"] = decode_label_encoded(df["day_of_week"], dow_domain)

dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
season_order = ["SPRING", "SUMMER", "AUTUMN", "WINTER"]

# 1. basic summary
section("PROCESSED MERGED DATASET (with TriageCategory) — SUMMARY")
print(f"Rows: {df.shape[0]:,}")
print(f"Date range: {df['DATE'].min().date()} to {df['DATE'].max().date()}")

subsection("Missing Values")
missing = missing_report(df)
print(missing if not missing.empty else "None")

subsection("Duplicates")
print(f"Duplicate rows: {df.duplicated().sum():,}")

subsection("Numeric Summary")
numeric_cols = df.select_dtypes(include=np.number).columns
print(df[numeric_cols].describe().T.round(2))

# 2. time_bin mismatch
subsection("time_bin_mismatch")
n_mismatch = df["time_bin_mismatch"].sum()
pct_mismatch = 100 * n_mismatch / len(df)
print(f"Mismatched rows: {n_mismatch:,} ({pct_mismatch:.2f}%)")

plt.figure(figsize=(7, 5))
df["time_bin_mismatch"].value_counts().rename({0: "Consistent", 1: "Mismatch"}).plot(
    kind="bar", color=["seagreen", "indianred"])
plt.title(f"time_bin vs hour Consistency ({pct_mismatch:.2f}% mismatched)")
plt.xticks(rotation=0)
plt.tight_layout()
save_plot(plot_dir, "01_time_bin_mismatch.png")

# 3. staffing by day of week
subsection("Staffing by Day of Week")
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="day_of_week", y="avg_concurrent", order=dow_order)
plt.title("avg_concurrent by Day of Week")
plt.xticks(rotation=30)
plt.tight_layout()
save_plot(plot_dir, "02_staffing_by_dow.png")

# 4. daily arrivals over seasons
subsection("Daily Arrivals by Season")
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="season", y="daily_arrivals", order=season_order)
plt.title("daily_arrivals by Season")
plt.tight_layout()
save_plot(plot_dir, "03_daily_arrivals_by_season.png")

# 5. TriageCategory breakdown (new vs archived old-dataset version)
if "TriageCategory" in df.columns:
    subsection("TriageCategory Breakdown")
    triage_counts = df["TriageCategory"].value_counts()
    print(triage_counts)
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(x=triage_counts.index.astype(str), y=triage_counts.values, color="slateblue")
    for i, val in enumerate(triage_counts.values):
        ax.text(i, val + triage_counts.max() * 0.01, f"{val:,}", ha="center", va="bottom", fontsize=10)
    plt.title("Patient Volume by TriageCategory (label-encoded; see console for raw counts)")
    plt.xlabel("TriageCategory (encoded)")
    plt.tight_layout()
    save_plot(plot_dir, "04_triagecategory_breakdown.png")

# 6. correlation matrix
subsection("Correlation Matrix")
corr_cols = [c for c in numeric_cols if c not in ["Over75"]]
corr_matrix = df[corr_cols].corr()
plt.figure(figsize=(17, 13))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Matrix — Processed Merged Dataset (with TriageCategory)")
plt.tight_layout()
save_plot(plot_dir, "05_correlation_matrix.png")

print("\nFull merged (processed) dataset EDA complete.")
