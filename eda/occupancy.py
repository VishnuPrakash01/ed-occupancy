import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils import save_plot, save_table_as_image, section, subsection, missing_report

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# occupancy.py - hourly occupancy series, the primary modelling dataset

plot_dir = project_root / "plots" / "eda" / "occupancy"
data_path = project_root / "data" / "processed" / "hourly_occupancy_with_triagecategory.csv"
ed_capacity = 57

df = pd.read_csv(data_path, parse_dates=["datetime"])
df = df.dropna(subset=["datetime"])
df = df.set_index("datetime")

dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
season_order = ["SPRING", "SUMMER", "AUTUMN", "WINTER"]

# 1. basic summary
section("HOURLY OCCUPANCY DATA (with TriageCategory) — SUMMARY (primary modelling dataset)")
print(f"Rows (hours): {df.shape[0]:,}")
print(f"Date range  : {df.index.min()} to {df.index.max()}")

subsection("Missing Values")
missing = missing_report(df)
print(missing if not missing.empty else "None")

subsection("Duplicates")
print(f"Duplicate timestamps: {df.index.duplicated().sum():,}")

# flag if this file is stale relative to the current features.py schema
expected_cols = {
    "arrivals", "departures", "net", "patients_present", "occupancy_rate_pct",
    "daily_admissions", "admission_load_ratio",
}
known_extra_cols = {
    "hour_of_day", "day_of_week", "day_name", "month", "year", "is_weekend",
    "season", "week_of_year", "unique_staff_working", "staff_hours", "avg_concurrent",
}
triage_prefixes = ("arrivals_triage_", "departures_triage_", "patients_present_triage_")
triage_cols = {c for c in df.columns if c.startswith(triage_prefixes)}
missing_expected = expected_cols - set(df.columns)
extra_unexpected = set(df.columns) - expected_cols - known_extra_cols - triage_cols
if missing_expected or extra_unexpected:
    print("\n[DATA-STALENESS WARNING] hourly_occupancy_with_triagecategory.csv columns don't match current features.py")
    if missing_expected:
        print(f"  Missing: {sorted(missing_expected)}")
    if extra_unexpected:
        print(f"  Unexpected: {sorted(extra_unexpected)}")
if triage_cols:
    print(f"\nTriageCategory hourly columns present: {sorted(triage_cols)}")

subsection("Numeric Summary")
numeric_cols = df.select_dtypes(include=np.number).columns
print(df[numeric_cols].describe().T.round(2))

# 2. occupancy distributions
subsection("Occupancy Distributions")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df["patients_present"], bins=50, kde=True, ax=axes[0])
axes[0].set_title("Distribution of patients_present")
sns.histplot(df["occupancy_rate_pct"], bins=50, kde=True, ax=axes[1], color="darkorange")
axes[1].axvline(100, color="red", linestyle="--", label="100% capacity")
axes[1].set_title("Distribution of occupancy_rate_pct")
axes[1].legend()
plt.tight_layout()
save_plot(plot_dir, "01_occupancy_distributions.png")

over_85 = (df["occupancy_rate_pct"] > 85).mean() * 100
over_100 = (df["occupancy_rate_pct"] > 100).mean() * 100
print(f"Hours > 85% capacity : {over_85:.1f}%")
print(f"Hours > 100% capacity: {over_100:.1f}%")

# 3. full time series + zoomed recent window
subsection("Occupancy Time Series")
daily_mean = df["patients_present"].resample("D").mean()
plt.figure(figsize=(15, 6))
plt.plot(daily_mean.index, daily_mean.values, linewidth=0.7, color="#4a6fa5")
plt.axhline(ed_capacity, color="#c0392b", linestyle="--", linewidth=1.3,
            label=f"ED capacity ({ed_capacity} beds)")
plt.title("Daily Mean Occupancy, 2014-2024", fontsize=14, fontweight="bold")
plt.xlabel("Date", fontsize=11)
plt.ylabel("Mean Patients Present", fontsize=11)
plt.legend(loc="upper left", frameon=True)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_plot(plot_dir, "02_occupancy_full_series_daily_mean.png")

recent_start = df.index.max() - pd.Timedelta(days=30)
recent = df.loc[recent_start:]
plt.figure(figsize=(14, 5))
plt.plot(recent.index, recent["patients_present"], linewidth=0.8)
plt.title(f"Hourly Occupancy — Last 30 Days ({recent_start.date()} to {df.index.max().date()})")
plt.tight_layout()
save_plot(plot_dir, "02_occupancy_zoomed_last_30d.png")

# 4. diurnal pattern
subsection("Diurnal Pattern")
by_hour = df.groupby("hour_of_day")["patients_present"].agg(["mean", "sem"])
ci95 = 1.96 * by_hour["sem"]
plt.figure(figsize=(11, 5))
plt.plot(by_hour.index, by_hour["mean"], marker="o")
plt.fill_between(by_hour.index, by_hour["mean"] - ci95, by_hour["mean"] + ci95, alpha=0.2)
plt.title("Mean Occupancy by Hour of Day (95% CI)")
plt.tight_layout()
save_plot(plot_dir, "03_occupancy_by_hour_of_day.png")

# 5. weekly pattern
subsection("Weekly Pattern")
if "day_name" in df.columns:
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x="day_name", y="patients_present", order=dow_order)
    plt.title("Occupancy by Day of Week")
    plt.xticks(rotation=30)
    plt.tight_layout()
    save_plot(plot_dir, "04_occupancy_by_dow.png")

if "is_weekend" in df.columns:
    print(df.groupby("is_weekend")["patients_present"].mean().rename({0: "Weekday", 1: "Weekend"}).round(1))

# 6. seasonal / yearly pattern
subsection("Seasonal and Yearly Pattern")
if "season" in df.columns:
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="season", y="patients_present", order=season_order)
    plt.title("Occupancy by Season")
    plt.tight_layout()
    save_plot(plot_dir, "05_occupancy_by_season.png")

yearly_occ = df.groupby("year")["patients_present"].mean().round(1)
print(yearly_occ)
plt.figure(figsize=(11, 5))
plt.plot(yearly_occ.index, yearly_occ.values, marker="o")
plt.title("Mean Occupancy by Year")
plt.tight_layout()
save_plot(plot_dir, "05_occupancy_trend_by_year.png")

# 7. admission load ratio
if "admission_load_ratio" in df.columns:
    subsection("admission_load_ratio")
    over_1 = (df["admission_load_ratio"] > 1.0).mean() * 100
    print(f"Hours with ratio > 1.0: {over_1:.1f}%")

    plt.figure(figsize=(10, 5))
    sns.histplot(df["admission_load_ratio"], bins=40, kde=True)
    plt.axvline(1.0, color="red", linestyle="--")
    plt.title("Distribution of admission_load_ratio")
    plt.tight_layout()
    save_plot(plot_dir, "07_admission_load_ratio_distribution.png")

    yearly_ratio = df.groupby("year")["admission_load_ratio"].mean().round(3)
    print(yearly_ratio)
    plt.figure(figsize=(11, 5))
    plt.plot(yearly_ratio.index, yearly_ratio.values, marker="o", color="purple")
    plt.title("Mean admission_load_ratio by Year")
    plt.tight_layout()
    save_plot(plot_dir, "07_admission_load_ratio_by_year.png")

# 8. staffing vs occupancy - hexbin rather than a scatter: at 96k hourly
# points a translucent scatter is mostly an overplotted blob (and doesn't
# even need the 10k-row subsample hexbin's binning handles the full
# series directly), while hexbin's density shading actually shows the
# vertical striping from avg_concurrent's small number of distinct
# backfilled values (Section 3.1.2) that the scatter version obscured.
subsection("Staffing vs Occupancy")
staffing_corr = df["avg_concurrent"].corr(df["patients_present"])
plt.figure(figsize=(11, 6))
hb = plt.hexbin(df["avg_concurrent"], df["patients_present"], gridsize=40, cmap="Blues", mincnt=1)
cbar = plt.colorbar(hb)
cbar.set_label("Hours")
plt.title("Staffing (avg_concurrent) vs Occupancy (patients_present)", fontsize=14, fontweight="bold")
plt.xlabel("avg_concurrent (staff on duty)", fontsize=11)
plt.ylabel("patients_present", fontsize=11)
plt.annotate(f"Pearson r = {staffing_corr:.3f}", xy=(0.02, 0.97), xycoords="axes fraction",
             fontsize=11, va="top", color="white",
             bbox=dict(boxstyle="round", fc="black", ec="none", alpha=0.55))
plt.tight_layout()
save_plot(plot_dir, "08_staffing_vs_occupancy.png")

df["staffing_decile"] = pd.qcut(df["avg_concurrent"], 10, duplicates="drop")
binned = df.groupby("staffing_decile", observed=True)["patients_present"].mean()
plt.figure(figsize=(11, 5))
binned.plot(kind="bar", color="darkcyan")
plt.title("Mean patients_present by avg_concurrent Decile")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
save_plot(plot_dir, "08_staffing_vs_occupancy_binned.png")

# 9. autocorrelation - justifies model lags (1, 2, 4, 8, 24, 168h)
subsection("Autocorrelation of patients_present")
max_lag = 200
series = df["patients_present"]
acf_vals = [series.autocorr(lag=k) for k in range(1, max_lag + 1)]

plt.figure(figsize=(14, 5))
plt.bar(range(1, max_lag + 1), acf_vals, width=1.0, color="steelblue")
model_lags = [1, 2, 4, 8, 24, 168]
for lag in model_lags:
    plt.axvline(lag, color="red", linestyle="--", alpha=0.5)
plt.title("Autocorrelation of patients_present (red = model lags)")
plt.xlabel("Lag (hours)")
plt.tight_layout()
save_plot(plot_dir, "09_autocorrelation.png")

print("Autocorrelation at model lags:")
for lag in model_lags:
    print(f"  lag={lag:>4}h : {series.autocorr(lag=lag):.3f}")

# 10. rolling mean illustration
subsection("Rolling Mean Illustration")
window_start = df.index.max() - pd.Timedelta(days=14)
window = df.loc[window_start:].copy()
window["rolling_mean_24h"] = window["patients_present"].rolling(24).mean()

plt.figure(figsize=(14, 5))
plt.plot(window.index, window["patients_present"], label="patients_present", alpha=0.5)
plt.plot(window.index, window["rolling_mean_24h"], label="24h rolling mean", linewidth=2)
plt.title("Occupancy vs 24h Rolling Mean, Last 14 Days")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "10_rolling_mean_illustration.png")

# 11. correlation matrix - sized to the number of columns rather than a
# fixed figsize, since this dataset's ~34 numeric columns (vs ~20-25 for
# the other EDA scripts' correlation matrices) made a fixed (15, 12) figure
# too cramped for the 2-decimal annotations to stay readable.
subsection("Correlation Matrix")
corr_cols = [c for c in numeric_cols if c != "staffing_decile"]
corr_matrix = df[corr_cols].corr()
fig_side = max(15, 0.55 * len(corr_cols))
plt.figure(figsize=(fig_side, fig_side * 0.85))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5,
            annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
plt.title("Correlation Matrix — Hourly Occupancy Dataset (with TriageCategory)", fontsize=14)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(fontsize=9)
plt.tight_layout()
save_plot(plot_dir, "11_correlation_matrix.png")

print("\nCorrelation with patients_present:")
print(corr_matrix["patients_present"].sort_values(ascending=False).round(3))

# 12. summary stats table
summary_cols = ["patients_present", "occupancy_rate_pct", "avg_concurrent"]
summary_cols = [c for c in summary_cols if c in df.columns]
summary_table = df[summary_cols].describe().round(2)
save_table_as_image(summary_table, plot_dir, "12_summary_stats_table.png",
                     title="Hourly Occupancy Dataset (with TriageCategory) — Summary Statistics")

print("\nHourly occupancy EDA complete.")
