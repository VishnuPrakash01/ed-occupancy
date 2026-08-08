import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils import save_plot, section, subsection, missing_report

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# raw_patient_data.py - raw patient attendance data (with TriageCategory).
# DATA FILE: synthetic_dataset_student_20260713(in).csv

plot_dir = project_root / "plots" / "eda" / "new_raw_patient_data"
data_path = project_root / "data" / "raw" / "synthetic_dataset_student_20260713(in).csv"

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
df.groupby("month").size().plot(kind="line", marker="o", title="Patient Arrivals by Month")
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

# 5. Admitted rate by season - a rate rather than a continuous distribution,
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

# 6. TriageCategory by season - only meaningful from 2017 onward (see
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

# 7. duplicates
subsection("Duplicates")
print(f"Duplicate rows: {df.duplicated().sum():,}")
print(f"Duplicate AttendanceIDs: {df['AttendanceID'].duplicated().sum():,}")

# 8. numeric summary
subsection("Numeric Summary")
numeric_cols = df.select_dtypes(include=np.number).columns
print(df[numeric_cols].describe().T.round(2))

# 9. presenting complaints
subsection("Presenting Complaints (top 15)")
top_complaints = df["PresentingComplaint_base"].value_counts().head(15)
print(top_complaints)
plt.figure(figsize=(10, 7))
sns.barplot(x=top_complaints.values, y=top_complaints.index, color="steelblue")
plt.title("Top 15 Presenting Complaints")
plt.tight_layout()
save_plot(plot_dir, "07_presenting_complaints.png")

# 10. ed zone breakdown
subsection("ED Zone Breakdown")
zone_counts = df["EdLocationName_base"].value_counts()
print(zone_counts)
plt.figure(figsize=(10, 6))
sns.barplot(x=zone_counts.values, y=zone_counts.index, color="teal")
plt.title("Patient Volume by ED Zone")
plt.tight_layout()
save_plot(plot_dir, "08_ed_zone_breakdown.png")

# 11. correlation matrix (numeric columns, now including TriageCategory)
subsection("Correlation Matrix")
corr_cols = [c for c in numeric_cols if c in df.columns]
corr_matrix = df[corr_cols].corr()
plt.figure(figsize=(13, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Matrix — New Raw Patient Data (incl. TriageCategory)")
plt.tight_layout()
save_plot(plot_dir, "10_correlation_matrix.png")

# 12. TriageCategory overview (2017-2024 only, where reliably populated)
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

# 13. KEY VALIDATION: does TTC decrease as priority increases (lower
# category number)? Directly tests the expectation raised in the meeting: "higher priority patients should have lower TTC
# values." If this holds, TriageCategory behaves like a real triage field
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

# 14. TTT_minutes by TriageCategory
subsection("TTT_minutes by TriageCategory")
ttt_by_triage = triage_df.groupby("TriageCategory")["TTT_minutes"].agg(["mean", "median", "std"]).round(1)
print(ttt_by_triage)
plt.figure(figsize=(9, 5))
sns.boxplot(data=triage_df, x="TriageCategory", y="TTT_minutes", showfliers=False, order=triage_order)
plt.title("TTT_minutes by TriageCategory (2017-2024)")
plt.xlabel("TriageCategory (1 = highest priority)")
plt.tight_layout()
save_plot(plot_dir, "13_ttt_by_triage_category.png")

# 15. TriageCategory vs Age - clinical plausibility check (higher-acuity
# categories often skew older/younger depending on presentation mix)
subsection("Age by TriageCategory")
age_by_triage = triage_df.groupby("TriageCategory")["Age"].mean().round(1)
print(age_by_triage)
plt.figure(figsize=(9, 5))
sns.boxplot(data=triage_df, x="TriageCategory", y="Age", showfliers=False, order=triage_order)
plt.title("Age by TriageCategory (2017-2024)")
plt.tight_layout()
save_plot(plot_dir, "14_age_by_triage_category.png")

# 16. TriageCategory vs Admission rate - higher-priority patients should be admitted more often in a realistic dataset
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

# 17. Admission Rate by ED Zone - which zones admit patients most often, a
# case-mix/acuity signal distinct from raw volume (Zone A/PAEDS see the
# most patients overall - section 10 - but that doesn't mean they admit
# the highest share of them). Restricted to zones with at least 1,000
# patients (using the zone_counts already computed in section 10 above) -
# EdLocationName_base has 27 distinct values, most with only a handful of
# rows (e.g. REGISTRATION=3, DISCHARGE=3, GARDEN_CORRIDOR=4, WALKING=18),
# so an unfiltered admission rate on those is just noise from a few
# patients, not a real signal - the same reasoning already applied to
# PresentingComplaint_base in section 9 (top-15 restriction).
subsection("Admission Rate by ED Zone")
min_zone_patients = 1000
low_sample_zones = zone_counts[zone_counts < min_zone_patients]
print(f"Excluding {len(low_sample_zones)} zones with fewer than {min_zone_patients:,} patients "
      f"(admission rate on these would be noise, not signal): {list(low_sample_zones.index)}")

valid_zones = zone_counts[zone_counts >= min_zone_patients].index
admit_by_zone = (
    df[df["EdLocationName_base"].isin(valid_zones)]
    .groupby("EdLocationName_base")["Admitted"].mean() * 100
).sort_values(ascending=False)
overall_admit_rate = df["Admitted"].mean() * 100
print(admit_by_zone.round(1))
print(f"\nOverall admission rate: {overall_admit_rate:.1f}%")

plt.figure(figsize=(12, 6))
admit_by_zone.plot(kind="bar", color="indianred")
plt.axhline(overall_admit_rate, color="black", linestyle="--", linewidth=1.5,
            label=f"Overall avg {overall_admit_rate:.1f}%")
plt.ylabel("% Admitted")
plt.xlabel("")
plt.title("Admission Rate by ED Zone (%)")
plt.xticks(rotation=30, ha="right")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "16_admission_rate_by_ed_zone.png")