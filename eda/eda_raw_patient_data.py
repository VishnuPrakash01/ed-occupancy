import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot, section, subsection, missing_report

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# eda_raw_patient_data.py - raw patient attendance data (with TriageCategory).
# Also investigates the lack-of-seasonality issue raised in the supervisor
# meeting: "Box plots revealed that features lacked distinct seasonality
# effects, with values appearing very similar across time."
#
# DATA FILE: synthetic_dataset_student_20260713(in).csv - DATE-fixed version.
# The earlier synthetic_dataset_student(in).csv had DATE populated for only
# ~4,900 of 777,176 rows (0.6%), a confirmed generator bug - see data.py
# section 2 for the investigation and the fix verification (0% missing,
# 100% consistent with year/month/hour in the new file). This script still
# analyses seasonality via year/month/hour/time_bin/season rather than DATE
# directly, since those columns are what the box-plot seasonality question
# in the meeting was actually about - DATE itself isn't needed for any
# analysis here, so nothing else in this script changes with the fix.
#
# NOTE ON TriageCategory 2014-2016: near-total missingness in those years
# is expected, not a synthesis defect - confirmed by the supervisor that
# the real ED system only started capturing triage electronically from
# 2017. Priority-stratified analysis should restrict to 2017-2024 for that
# reason, not because the earlier years are broken.
#
# "Address" (fixing the synthetic generator so it injects real seasonal
# variation) is on the supervisor's side, since that's where the data is
# generated. This script's job is "investigate": quantify how weak the
# seasonal signal actually is, so there's something concrete to hand back.

plot_dir = os.path.join(project_root, "plots", "eda", "new_raw_patient_data")
data_path = os.path.join(project_root, "data", "raw", "synthetic_dataset_student_20260713(in).csv")

df = pd.read_csv(data_path, low_memory=False)

season_order = ["SPRING", "SUMMER", "AUTUMN", "WINTER"]
seasonality_cols = ["TTC_minutes", "TTT_minutes", "HoursinEd", "Age", "Admitted"]

# 1. basic summary
section("RAW PATIENT DATA — SUMMARY (seasonality investigation)")
print(f"Rows   : {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")
print(f"Year range: {df['year'].min()} to {df['year'].max()}  "
      f"(DATE now fully populated - fixed 2026-07-13, see note above; "
      f"this script still uses year/month/hour/season throughout, as before)")

subsection("Missing Values")
missing = missing_report(df)
print(missing if not missing.empty else "None")

subsection("Rows per Year")
year_counts = df.groupby("year").size()
print(year_counts)

covid_year = 2020
bar_colors = ["#c0392b" if y == covid_year else "#4a6fa5" for y in year_counts.index]

sns.set_style("whitegrid")
fig, ax = plt.subplots(figsize=(14, 6))
bars = ax.bar(year_counts.index.astype(str), year_counts.values, color=bar_colors, width=0.7)

for bar, val in zip(bars, year_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + year_counts.max() * 0.01,
            f"{val:,}", ha="center", va="bottom", fontsize=10)

if covid_year in year_counts.index:
    covid_idx = list(year_counts.index).index(covid_year)
    ax.annotate(
        "COVID-19\ndip",
        xy=(covid_idx, year_counts[covid_year]),
        xytext=(covid_idx + 1.3, year_counts[covid_year] + year_counts.max() * 0.15),
        color="#c0392b", fontsize=10, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.5),
    )

ax.set_title("Patient Arrivals by Year", fontsize=16, fontweight="bold")
ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("Patient Count", fontsize=12)
ax.grid(axis="y", alpha=0.4)
ax.set_axisbelow(True)
legend_patch = plt.Rectangle((0, 0), 1, 1, fc="#c0392b")
ax.legend([legend_patch], ["COVID-19 impact"], loc="upper left", fontsize=10, frameon=True)

plt.tight_layout()
save_plot(plot_dir, "00_patients_per_year.png")

# 2. patient volume by month / season - is there even a volume seasonality signal?
subsection("Patient Volume by Month / Season")
plt.figure(figsize=(10, 5))
df.groupby("month").size().plot(kind="line", marker="o", title="Patient Arrivals by Month (all years pooled)")
plt.ylabel("Count")
plt.xlabel("Month")
plt.tight_layout()
save_plot(plot_dir, "01_patients_per_month.png")

plt.figure(figsize=(8, 5))
df.groupby("season").size().reindex(season_order).plot(kind="bar", color="steelblue")
plt.title("Patient Volume by Season")
plt.ylabel("Count")
plt.tight_layout()
save_plot(plot_dir, "01_patients_per_season.png")

volume_by_season = df.groupby("season").size().reindex(season_order)
volume_spread_pct = 100 * (volume_by_season.max() - volume_by_season.min()) / volume_by_season.mean()
print(f"Volume by season: {volume_by_season.to_dict()}")
print(f"Spread across seasons: {volume_spread_pct:.1f}% of mean "
      f"(a genuine ED would typically show a much larger winter/summer swing)")

# 3. box plots of key features by season - the specific plot type flagged
# in the meeting as showing "very similar" values across time
subsection("Feature Distributions by Season (box plots)")
box_cols = ["TTC_minutes", "TTT_minutes", "HoursinEd", "Age"]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, col in zip(axes.flat, box_cols):
    sns.boxplot(data=df, x="season", y=col, order=season_order, showfliers=False, ax=ax)
    ax.set_title(f"{col} by Season")
plt.tight_layout()
save_plot(plot_dir, "02_boxplots_by_season.png")

# 4. box plots by month (finer-grained than season - 12 points instead of 4)
subsection("TTC_minutes / TTT_minutes by Month (box plots)")
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.boxplot(data=df, x="month", y="TTC_minutes", showfliers=False, ax=axes[0])
axes[0].set_title("TTC_minutes by Month")
sns.boxplot(data=df, x="month", y="TTT_minutes", showfliers=False, ax=axes[1])
axes[1].set_title("TTT_minutes by Month")
plt.tight_layout()
save_plot(plot_dir, "03_ttc_ttt_by_month.png")

# 5. quantify how weak the seasonal signal is: eta-squared (fraction of
# total variance explained by season) for each feature - 0 means season
# explains none of the variance (values genuinely look "very similar
# across time" as the meeting observed), 1 means season fully determines
# the value. No dependency beyond pandas/numpy (kept consistent with the
# rest of this codebase, which doesn't use scipy anywhere).
subsection("Seasonality Strength (eta-squared: variance explained by season)")


def eta_squared_by_group(frame, value_col, group_col):
    clean = frame[[value_col, group_col]].dropna()
    grand_mean = clean[value_col].mean()
    ss_total = ((clean[value_col] - grand_mean) ** 2).sum()
    if ss_total == 0:
        return 0.0
    group_means = clean.groupby(group_col)[value_col].mean()
    group_sizes = clean.groupby(group_col)[value_col].size()
    ss_between = (group_sizes * (group_means - grand_mean) ** 2).sum()
    return ss_between / ss_total


eta_results = {}
for col in seasonality_cols:
    if col in df.columns:
        eta_season = eta_squared_by_group(df, col, "season")
        eta_month = eta_squared_by_group(df, col, "month")
        eta_results[col] = {"eta2_season": round(eta_season, 5), "eta2_month": round(eta_month, 5)}

eta_df = pd.DataFrame(eta_results).T
print(eta_df)
print(
    "\nFor reference, real-world ED data typically shows eta-squared in the "
    "0.01-0.05+ range for admission-related features by season (small but "
    "non-trivial). Values well under 0.001 here mean season/month explain "
    "essentially none of the variance in these features - the quantitative "
    "version of the 'values appear very similar across time' finding from "
    "the meeting."
)

plt.figure(figsize=(9, 5))
eta_df["eta2_season"].plot(kind="bar", color="darkorange")
plt.axhline(0.01, color="gray", linestyle="--", linewidth=1, label="Weak real-world seasonal effect (~0.01)")
plt.ylabel("Eta-squared (variance explained by season)")
plt.title("Seasonality Strength by Feature")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "04_seasonality_strength_eta_squared.png")

# 6. Admitted rate by season - a rate rather than a continuous distribution,
# so shown separately rather than as a box plot
subsection("Admission Rate by Season")
admit_by_season = df.groupby("season")["Admitted"].mean().reindex(season_order) * 100
print(admit_by_season.round(2))
plt.figure(figsize=(8, 5))
admit_by_season.plot(kind="bar", color="indianred")
plt.ylabel("Admitted (%)")
plt.title("Admission Rate by Season")
plt.tight_layout()
save_plot(plot_dir, "05_admission_rate_by_season.png")

# 7. TriageCategory by season - only meaningful from 2017 onward (see
# data.py section 2 for the year-coverage constraint), so restricted here.
# TriageCategory is a required column for this script (it's specifically the
# "with TriageCategory" data file) rather than an optional extra - `triage_df`
# built here is reused by every remaining section (14-19 below), so this is
# a hard requirement, not a soft "if present" check that would otherwise
# leave those later sections raising a NameError on triage_df.
if "TriageCategory" not in df.columns:
    raise KeyError(
        "TriageCategory column not found - this script requires the "
        "'with TriageCategory' patient dataset (see data_path above)."
    )

subsection("TriageCategory Distribution by Season (2017-2024 only, where populated)")
triage_df = df[(df["year"] >= 2017) & df["TriageCategory"].notna()].copy()
triage_by_season = (
    pd.crosstab(triage_df["season"], triage_df["TriageCategory"], normalize="index")
    .reindex(season_order) * 100
)
print(triage_by_season.round(1))

triage_by_season.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="RdYlGn_r")
plt.ylabel("% of patients")
plt.title("TriageCategory Mix by Season (2017-2024)")
plt.legend(title="TriageCategory", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
save_plot(plot_dir, "06_triage_category_by_season.png")

eta_triage_season = eta_squared_by_group(triage_df, "TriageCategory", "season")
print(f"\nTriageCategory eta-squared by season: {eta_triage_season:.5f}")

# 8. duplicates
subsection("Duplicates")
print(f"Duplicate rows: {df.duplicated().sum():,}")
print(f"Duplicate AttendanceIDs: {df['AttendanceID'].duplicated().sum():,}")

# 9. numeric summary
subsection("Numeric Summary")
numeric_cols = df.select_dtypes(include=np.number).columns
print(df[numeric_cols].describe().T.round(2))

# 10. presenting complaints
subsection("Presenting Complaints (top 15)")
top_complaints = df["PresentingComplaint_base"].value_counts().head(15)
print(top_complaints)
plt.figure(figsize=(10, 7))
sns.barplot(x=top_complaints.values, y=top_complaints.index, color="steelblue")
plt.title("Top 15 Presenting Complaints")
plt.tight_layout()
save_plot(plot_dir, "07_presenting_complaints.png")

# 11. ed zone breakdown
subsection("ED Zone Breakdown")
zone_counts = df["EdLocationName_base"].value_counts()
print(zone_counts)
plt.figure(figsize=(10, 6))
sns.barplot(x=zone_counts.values, y=zone_counts.index, color="teal")
plt.title("Patient Volume by ED Zone")
plt.tight_layout()
save_plot(plot_dir, "08_ed_zone_breakdown.png")

# 13. correlation matrix (numeric columns, now including TriageCategory)
subsection("Correlation Matrix")
corr_cols = [c for c in numeric_cols if c in df.columns]
corr_matrix = df[corr_cols].corr()
plt.figure(figsize=(13, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Matrix — New Raw Patient Data (incl. TriageCategory)")
plt.tight_layout()
save_plot(plot_dir, "10_correlation_matrix.png")

# 14. TriageCategory overview (2017-2024 only, where reliably populated)
subsection("TriageCategory Overview (2017-2024)")
triage_counts = triage_df["TriageCategory"].value_counts().sort_index()
print(triage_counts)
print(f"\n% by category:")
print((triage_counts / triage_counts.sum() * 100).round(1))

plt.figure(figsize=(8, 5))
triage_counts.plot(kind="bar", color="slateblue")
plt.xlabel("TriageCategory (1 = highest priority)")
plt.ylabel("Count")
plt.title("TriageCategory Distribution (2017-2024)")
plt.tight_layout()
save_plot(plot_dir, "11_triage_category_distribution.png")

# 15. KEY VALIDATION: does TTC decrease as priority increases (lower
# category number)? Directly tests the expectation raised in the
# supervisor meeting: "higher priority patients should have lower TTC
# values." If this holds, TriageCategory behaves like a real triage field;
# if it doesn't, that's worth flagging back to Alison alongside the DATE
# issue, since it would affect whether the synthetic TriageCategory values
# are usable for the priority-allocation analysis at all.
subsection("TTC_minutes by TriageCategory (validates expected priority ordering)")
triage_order = sorted(triage_df["TriageCategory"].unique())
ttc_by_triage = triage_df.groupby("TriageCategory")["TTC_minutes"].agg(["mean", "median", "std"]).round(1)
print(ttc_by_triage)

plt.figure(figsize=(9, 5))
sns.boxplot(data=triage_df, x="TriageCategory", y="TTC_minutes", showfliers=False, order=triage_order)
plt.title("TTC_minutes by TriageCategory (2017-2024)")
plt.xlabel("TriageCategory (1 = highest priority)")
plt.tight_layout()
save_plot(plot_dir, "12_ttc_by_triage_category.png")

is_monotonic_increasing = ttc_by_triage.loc[triage_order, "mean"].is_monotonic_increasing
print(f"\nMean TTC increases monotonically from priority 1 to 5: {is_monotonic_increasing}")
if is_monotonic_increasing:
    print("Matches clinical expectation - higher-priority (lower-numbered) patients are seen faster.")
else:
    print("Does NOT cleanly match clinical expectation - worth flagging, since TriageCategory "
          "should predict TTC if it reflects genuine triage urgency.")

# 16. TTT_minutes by TriageCategory
subsection("TTT_minutes by TriageCategory")
ttt_by_triage = triage_df.groupby("TriageCategory")["TTT_minutes"].agg(["mean", "median", "std"]).round(1)
print(ttt_by_triage)
plt.figure(figsize=(9, 5))
sns.boxplot(data=triage_df, x="TriageCategory", y="TTT_minutes", showfliers=False, order=triage_order)
plt.title("TTT_minutes by TriageCategory (2017-2024)")
plt.xlabel("TriageCategory (1 = highest priority)")
plt.tight_layout()
save_plot(plot_dir, "13_ttt_by_triage_category.png")

# 17. TriageCategory vs Age - clinical plausibility check (higher-acuity
# categories often skew older/younger depending on presentation mix)
subsection("Age by TriageCategory")
age_by_triage = triage_df.groupby("TriageCategory")["Age"].mean().round(1)
print(age_by_triage)
plt.figure(figsize=(9, 5))
sns.boxplot(data=triage_df, x="TriageCategory", y="Age", showfliers=False, order=triage_order)
plt.title("Age by TriageCategory (2017-2024)")
plt.tight_layout()
save_plot(plot_dir, "14_age_by_triage_category.png")

# 18. TriageCategory vs Admission rate - higher-priority patients should
# be admitted more often in a realistic dataset
subsection("Admission Rate by TriageCategory")
admit_by_triage = triage_df.groupby("TriageCategory")["Admitted"].mean() * 100
print(admit_by_triage.round(1))
plt.figure(figsize=(9, 5))
admit_by_triage.reindex(triage_order).plot(kind="bar", color="firebrick")
plt.ylabel("Admitted (%)")
plt.xlabel("TriageCategory (1 = highest priority)")
plt.title("Admission Rate by TriageCategory (2017-2024)")
plt.tight_layout()
save_plot(plot_dir, "15_admission_rate_by_triage_category.png")

# 19. TriageCategory mix by hour of day - operational pattern check (e.g.
# does the highest-priority share rise overnight, as is often seen in
# real EDs)
subsection("TriageCategory Mix by Hour of Day")
triage_by_hour = pd.crosstab(triage_df["hour"], triage_df["TriageCategory"], normalize="index") * 100
plt.figure(figsize=(13, 6))
sns.heatmap(triage_by_hour.T, cmap="YlOrRd", annot=False, cbar_kws={"label": "% of patients"})
plt.title("TriageCategory Mix by Hour of Day (2017-2024)")
plt.xlabel("Hour of Day")
plt.ylabel("TriageCategory")
plt.tight_layout()
save_plot(plot_dir, "16_triage_category_by_hour.png")

# 20. Old vs new dataset - distribution comparison for shared columns.
# Loaded separately here (not merged - see data.py section 2 for why the
# two files can't be combined row-for-row) purely to compare shapes.
subsection("Old vs New Dataset - Distribution Comparison")
old_data_path = os.path.join(project_root, "data", "raw", "synthetic_dataset_20260402(in).csv")
old_compare_df = pd.read_csv(old_data_path, usecols=["TTC_minutes", "TTT_minutes", "HoursinEd", "Age"])

compare_cols = ["TTC_minutes", "TTT_minutes", "HoursinEd", "Age"]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, col in zip(axes.flat, compare_cols):
    old_clipped = old_compare_df[col].clip(upper=old_compare_df[col].quantile(0.99))
    new_clipped = df[col].clip(upper=df[col].quantile(0.99))
    sns.kdeplot(old_clipped, ax=ax, label="Old file", fill=True, alpha=0.3)
    sns.kdeplot(new_clipped, ax=ax, label="New file", fill=True, alpha=0.3)
    ax.set_title(f"{col}: Old vs New (clipped to 99th pct)")
    ax.legend()
plt.tight_layout()
save_plot(plot_dir, "17_old_vs_new_distribution_comparison.png")

print("\nNew raw patient data seasonality investigation complete.")
