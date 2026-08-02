import os

import pandas as pd

"""
backfill_staff.py

Replicates the manual Excel process for generating the full 2014-2024
backfilled staffing dataset from the actual Jul 2024 - Jan 2025 rota data.

Column formulas (matching original Excel exactly):
    avg_unique_staff     = day-of-week mean of unique_staff_working
    unique_staff_working = round(avg_unique_staff)
    staff_hours          = unique_staff_working x 8
    avg_concurrent       = IF(Day IN (Saturday, Sunday),
                               unique_staff_working / 2,
                               unique_staff_working / 3)

Steps:
    1. Load actual rota staff data (Jul 2024 - Jan 2025)
    2. Compute day-of-week averages (avg_unique_staff)
    3. Derive all other columns using the formulas above
    4. Generate full daily date range: 2014-01-01 to 2024-12-31
    5. Map day-of-week values onto every date
    6. Apply 1.6% annual decay going backwards from 2024
           decay_factor = 0.984 ^ (2024 - year)
    7. Save to data/generated/ as CSV

Decay rationale (HSE National Service Plan):
    HSE reported 1.6% annual growth in ED staffing.
    https://about.hse.ie/news/hse-publishes-2024-annual-report-advancing-reform-to-deliver-better-care/
    To estimate prior years we reverse: multiply by 0.984 per year back.
"""

decay_rate  = 0.016
base_year   = 2024
start_year  = 2014
input_path  = "../data/raw/staff_coverage_daily_aggregates.csv"
output_path = "../data/generated/staff_coverage_backfilled.csv"

"""
1. Load actual raw rota staff data
   Using all available data gives the same weekday counts as the original
   Excel, which included Jan 2025 rows in the averages.
"""

staff_df = pd.read_csv(input_path, parse_dates=["date"])
staff_df["day_of_week"] = staff_df["date"].dt.day_name()

print(f"[staff_df]  Loaded {len(staff_df):,} rows")
print(f"            Date range : {staff_df['date'].min().date()} to {staff_df['date'].max().date()}")
print(f"            Weekday counts:\n{staff_df['day_of_week'].value_counts().sort_index()}")

"""
2. Compute day-of-week average for unique_staff_working
"""

dow_avg = (
    staff_df
    .groupby("day_of_week")
    .agg(avg_unique_staff=("unique_staff_working", "mean"))
    .reset_index()
)

"""
3. Derive all other columns using the exact Excel formulas:
   unique_staff_working = round(avg_unique_staff)
   staff_hours          = unique_staff_working x 8
   avg_concurrent       = unique_staff_working / 2  if weekend
                          unique_staff_working / 3  if weekday
"""

dow_avg["unique_staff_working"] = dow_avg["avg_unique_staff"].round().astype(int)
dow_avg["staff_hours"]          = dow_avg["unique_staff_working"] * 8

weekends = ["Saturday", "Sunday"]
dow_avg["avg_concurrent"] = dow_avg.apply(
    lambda r: r["unique_staff_working"] / 2
              if r["day_of_week"] in weekends
              else r["unique_staff_working"] / 3,
    axis=1,
)

print("\n[Day-of-week base values (2024)]")
print(dow_avg.to_string(index=False))

"""
4. Generate full daily date range: start_year-01-01 to base_year-12-31
"""

full_dates = pd.DataFrame({
    "date": pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{base_year}-12-31",
        freq="D",
    )
})
full_dates["year"]        = full_dates["date"].dt.year
full_dates["day"]         = full_dates["date"].dt.day_name()
full_dates["day_of_week"] = full_dates["day"]

print(f"\n[Date range]  {len(full_dates):,} days  ({full_dates['date'].min().date()} to {full_dates['date'].max().date()})")

"""
5. Map day-of-week values onto every date
"""

full_df = full_dates.merge(dow_avg, on="day_of_week", how="left")

"""
6. Apply 1.6% annual decay going backwards from base_year
   All numeric staffing columns are decayed.
   Integer columns re-derived after decay.
"""

full_df["decay_factor"] = (1 - decay_rate) ** (base_year - full_df["year"])

for col in ["avg_unique_staff", "avg_concurrent"]:
    full_df[col] = full_df[col] * full_df["decay_factor"]

full_df["unique_staff_working"] = full_df["avg_unique_staff"].round().astype(int)
# staff_hours is RE-DERIVED from the post-decay unique_staff_working (matching
# the exact Excel formula: staff_hours = unique_staff_working x 8), rather than
# decayed independently and then rounded. Decaying it independently (as before)
# could disagree with unique_staff_working x 8 by several hours once both
# values are rounded separately (e.g. unique_staff_working rounds back up to
# the pre-decay integer while the independently-decayed staff_hours rounds
# down), silently breaking the formula this script exists to replicate.
full_df["staff_hours"]          = full_df["unique_staff_working"] * 8
full_df["avg_concurrent"]       = full_df["avg_concurrent"].round(6)

"""
7. Final output
"""

output_df = (
    full_df[["date", "year", "day", "avg_unique_staff",
             "unique_staff_working", "staff_hours", "avg_concurrent"]]
    .reset_index(drop=True)
)

print(f"\n[Output]  {len(output_df):,} rows x {output_df.shape[1]} columns")

print("\n2024 weekday averages:")
dow_cols = ["avg_unique_staff", "unique_staff_working", "staff_hours", "avg_concurrent"]
sample = output_df[output_df["year"] == base_year].groupby("day")[dow_cols].first().sort_index()
print(sample.to_string())

os.makedirs(os.path.dirname(output_path), exist_ok=True)
output_df.to_csv(output_path, index=False)
print(f"\n[Saved]  {output_path}")
