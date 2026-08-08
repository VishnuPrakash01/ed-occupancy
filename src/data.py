import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils import save_plot

import pandas as pd
import matplotlib.pyplot as plt

"""
data.py
Loads the primary data sources and produces the merged dataset used by the
rest of the pipeline: the raw patient dataset (with TriageCategory).

Section order:
    1. Load patient data (with TriageCategory)
    2. Load actual rota staff data   (Jul 2024 - Jan 2025)
    3. Load full backfilled staffing (2014 - 2024)
    4. Merge + save: patient data (TriageCategory) + full staff
"""

staff_path      = Path("../data/raw/staff_coverage_daily_aggregates.csv")
full_staff_path = Path("../data/generated/staff_coverage_backfilled.csv")

"""
1. RAW PATIENT DATA (with TriageCategory)
"""

patient_path = Path("../data/raw/synthetic_dataset_student_20260713(in).csv")
patient_df = pd.read_csv(patient_path, low_memory=False)

print(f"[patient_df] {patient_df.shape[0]:,} rows x {patient_df.shape[1]} columns")
print(f"                 Columns: {list(patient_df.columns)}")

date_populated = patient_df["DATE"].notnull().sum()
date_missing_pct = 100 * (1 - date_populated / len(patient_df))
print(f"                 DATE populated: {date_populated:,} of {len(patient_df):,} rows "
      f"({date_missing_pct:.1f}% missing)")

patient_df["DATE"] = pd.to_datetime(patient_df["DATE"], format="mixed", dayfirst=False)
patient_df["date"] = patient_df["DATE"].dt.normalize()

date_year_match_pct  = 100 * (patient_df["DATE"].dt.year == patient_df["year"]).mean()
date_month_match_pct = 100 * (patient_df["DATE"].dt.month == patient_df["month"]).mean()
date_hour_match_pct  = 100 * (patient_df["DATE"].dt.hour == patient_df["hour"]).mean()
print(f"                 DATE range: {patient_df['DATE'].min().date()} to {patient_df['DATE'].max().date()}")
print(f"                 DATE vs year/month/hour columns consistency: "
      f"{date_year_match_pct:.1f}% / {date_month_match_pct:.1f}% / {date_hour_match_pct:.1f}%")

if "TriageCategory" in patient_df.columns:
    triage_missing_by_year = (
        patient_df.groupby("year")["TriageCategory"]
        .apply(lambda s: s.isnull().mean() * 100)
        .round(1)
    )
    print(f"\n                 TriageCategory missing % by year:")
    print(triage_missing_by_year.to_string())

    plt.figure(figsize=(10, 5))
    plt.bar(triage_missing_by_year.index.astype(str), triage_missing_by_year.values, color="indianred")
    plt.axhline(50, color="gray", linestyle="--", linewidth=1)
    plt.ylabel("TriageCategory missing (%)")
    plt.xlabel("Year")
    plt.title("TriageCategory Missingness by Year")
    plt.tight_layout()
    save_plot(project_root / "plots" / "data", "triage_category_missing_by_year.png")

missing_pct = (patient_df.isnull().sum() / len(patient_df) * 100)
missing_report = missing_pct[missing_pct > 0].sort_values(ascending=False)
print(f"\n[missing_report] Columns with missing values:")
print(missing_report.round(2).to_string() if not missing_report.empty else "None")

"""
2. ACTUAL ROTA STAFF DATA (Jul 2024 - Jan 2025)
Real staffing aggregates derived from the staff rota file.
"""

staff_df = pd.read_csv(staff_path, parse_dates=["date"])

print(f"\n[staff_df]      {staff_df.shape[0]:,} rows x {staff_df.shape[1]} columns")
print(f"                Date range: {staff_df['date'].min().date()} to {staff_df['date'].max().date()}")
print(f"                Columns: {list(staff_df.columns)}")

"""
2b. DIAGNOSTIC MERGE: patient data + ACTUAL (real) rota staff data
Direct left join against the real, sparse rota - NOT used for modelling.
Quantifies exactly how much of the full patient date range has no real
staffing ground truth (everything outside the Jul 2024-Jan 2025 rota
window), and gives preprocessing.py's later backfill-vs-actual validation
step something to check against. See MDs/Chapter3_Methodology.md /
LaTeX_Chapters/Chapter3_Methodology.tex, Section 3.1.1 (First merge
attempt) for the write-up of this diagnostic.
"""

merged_actual_staff = pd.merge(patient_df, staff_df, on="date", how="left")
actual_staff_missing_pct = 100 * merged_actual_staff["avg_concurrent"].isnull().mean()

print(f"\n[merged_actual_staff] (diagnostic - real rota merge, not used for modelling)")
print(f"Shape      : {merged_actual_staff.shape}")
print(f"Rows with no real staffing ground truth: {actual_staff_missing_pct:.1f}% "
      f"(everything outside Jul 2024-Jan 2025)")

merged_actual_staff_path = Path("../data/merged/merged_patient_staff_data.csv")
merged_actual_staff_path.parent.mkdir(parents=True, exist_ok=True)
merged_actual_staff.to_csv(merged_actual_staff_path, index=False)
print(f"[merged_actual_staff]  Saved to {merged_actual_staff_path}")

"""
3. FULL BACKFILLED STAFFING DATA (2014-2024)
Day-of-week averages from Jul-Dec 2024 rota, backfilled to 2014 using
HSE 1.6% annual growth rate in reverse (x0.984^(2024-year)).
"""

full_staff_df = pd.read_csv(
    full_staff_path,
    usecols=["date", "day", "avg_unique_staff", "unique_staff_working",
             "staff_hours", "avg_concurrent"],
    parse_dates=["date"],
)

print(f"\n[full_staff_df] {full_staff_df.shape[0]:,} rows x {full_staff_df.shape[1]} columns")
print(f"                Date range: {full_staff_df['date'].min().date()} to {full_staff_df['date'].max().date()}")
print(f"                Nulls: {full_staff_df.isnull().sum().to_dict()}")

"""
4. MERGE + SAVE: patient data (TriageCategory) + full_staff_df
Left join - retains all patient rows. Staffing values repeat for all
patients on the same calendar day.
"""

merged_full_staff_df_with_triagecategory = pd.merge(
    patient_df,
    full_staff_df,
    on="date",
    how="left",
)

print(f"\n[merged_full_staff_df_with_triagecategory]")
print(f"Shape      : {merged_full_staff_df_with_triagecategory.shape}")
print(f"Date range : {merged_full_staff_df_with_triagecategory['DATE'].min().date()} to "
      f"{merged_full_staff_df_with_triagecategory['DATE'].max().date()}")
print(f"Nulls      : {merged_full_staff_df_with_triagecategory.isnull().sum().to_dict()}")

merged_with_triage_path = Path("../data/merged/merged_patient_fullstaff_dataset_with_triagecategory.csv")
merged_with_triage_path.parent.mkdir(parents=True, exist_ok=True)
merged_full_staff_df_with_triagecategory.to_csv(merged_with_triage_path, index=False)
print(f"[merged_full_staff_df_with_triagecategory]  Saved to {merged_with_triage_path}")
