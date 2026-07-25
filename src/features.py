import pandas as pd
from data import new_patient_df

# ---------------------------------------------------------------------------
# features.py
# Computes hourly ED occupancy (patients physically present at each hour).
#
# Per the supervisor meeting (Alison - "only the new dataset going
# forward"), this script now runs new_patient_df (TriageCategory) ONLY. The
# original pre-TriageCategory dataset run has been archived to
# old_dataset/src/features.py (self-contained, unchanged behaviour) for
# reproducibility - it is no longer run as part of this main pipeline.
#
#   occupancy_with_triagecategory (new_patient_df, TriageCategory added,
#                                   DATE fixed 2026-07-13)
#     -> data/processed/hourly_occupancy_with_triagecategory.csv
#     -> data/processed/patient_with_occupancy_with_triagecategory.csv
#     Adds hourly arrival counts broken down by TriageCategory
#     (arrivals_triage_<level>). TriageCategory is 100%/91.7% missing for
#     2014/2015/2016 (electronic capture only started 2017, per supervisor) -
#     those rows are bucketed into an explicit arrivals_triage_UNKNOWN column
#     rather than dropped, so the gap stays visible instead of being silently
#     absorbed into the totals.
#
# Output file names keep the "_with_triagecategory" suffix (see data.py
# header note) rather than being renamed to the old dataset's plain names.
#
# Method: Sweep-line algorithm
#   +1 event at arrival_hour, -1 event at departure_hour.
#   Cumulative sum = patients present at each hour.
#   Time complexity: O(n) - efficient for 777k rows.
# ---------------------------------------------------------------------------

hours_in_ed_cap = 48.0   # cap unrealistic synthetic outliers
ed_capacity     = 57     # UHL ED physical capacity: ambulatory assessment bays +
                         # CDU beds + cubicles + resus bays (HIQA 2025 Data Analysis
                         # Report, Table 3.4). The 82 figure in HIQA May 2024 inspection
                         # referred to 82 PATIENTS present at inspection, not bed count.
staff_path = "../data/generated/staff_coverage_backfilled.csv"

full_staff_df = pd.read_csv(
    staff_path,
    usecols=["date", "avg_concurrent", "unique_staff_working", "staff_hours"],
    parse_dates=["date"],
)
full_staff_df["date"] = pd.to_datetime(full_staff_df["date"])


def build_hourly_occupancy(patient_df, hourly_output_path, patient_output_path, include_triage=True):
    """
    Full sweep-line hourly occupancy reconstruction + staffing merge +
    admission load ratio + occupancy_at_arrival.
    """
    df = patient_df.copy()
    df["DATE"] = pd.to_datetime(df["DATE"], format="mixed", dayfirst=False)

    # -----------------------------------------------------------------
    # 1. Prepare patient data
    # -----------------------------------------------------------------
    df["HoursinEd_capped"] = df["HoursinEd"].clip(upper=hours_in_ed_cap)

    capped_n   = (df["HoursinEd"] > hours_in_ed_cap).sum()
    capped_pct = 100 * capped_n / len(df)
    print(f"HoursinEd capped at {hours_in_ed_cap}h: {capped_n:,} rows ({capped_pct:.1f}%)")

    df["arrival_hour"] = df["DATE"].dt.floor("h")
    df["departure_dt"]   = df["DATE"] + pd.to_timedelta(df["HoursinEd_capped"], unit="h")
    df["departure_hour"] = df["departure_dt"].dt.floor("h")

    # -----------------------------------------------------------------
    # 2. Sweep-line: patients_present at each hour
    # -----------------------------------------------------------------
    arrivals   = df.groupby("arrival_hour").size().rename("arrivals")
    departures = df.groupby("departure_hour").size().rename("departures")

    all_hours = pd.date_range(
        start=df["arrival_hour"].min(),
        end=df["departure_hour"].max(),
        freq="h",
    )

    hourly = pd.DataFrame(index=all_hours)
    hourly.index.name = "datetime"
    hourly = hourly.join(arrivals).join(departures).fillna(0).astype(int)

    hourly["net"]              = hourly["arrivals"] - hourly["departures"]
    hourly["patients_present"] = hourly["net"].cumsum().clip(lower=0)
    hourly["occupancy_rate_pct"] = (hourly["patients_present"] / ed_capacity * 100).round(2)

    print(f"\nHourly occupancy computed: {len(hourly):,} hours")
    print(f"  Date range   : {hourly.index.min()} to {hourly.index.max()}")
    print(f"  Mean present : {hourly['patients_present'].mean():.1f} patients")
    print(f"  Max present  : {hourly['patients_present'].max()} patients")
    print(f"  Mean occ rate: {hourly['occupancy_rate_pct'].mean():.1f}%")
    print(f"  Hours > 85%  : {(hourly['occupancy_rate_pct'] > 85).sum():,} "
          f"({100*(hourly['occupancy_rate_pct']>85).mean():.1f}% of hours)")
    print(f"  Hours >100%  : {(hourly['occupancy_rate_pct'] > 100).sum():,} "
          f"({100*(hourly['occupancy_rate_pct']>100).mean():.1f}% of hours)")

    # -----------------------------------------------------------------
    # 3. Time features
    # -----------------------------------------------------------------
    hourly["hour_of_day"] = hourly.index.hour
    hourly["day_of_week"] = hourly.index.dayofweek        # 0=Mon, 6=Sun
    hourly["day_name"]    = hourly.index.day_name()
    hourly["month"]       = hourly.index.month
    hourly["year"]        = hourly.index.year
    hourly["is_weekend"]  = (hourly["day_of_week"] >= 5).astype(int)

    # ISO week number (Alison O'Connor, meeting - added to test whether
    # lag_168h's importance is genuinely a 1-week-cycle effect or is really
    # proxying for week-of-year/seasonality; ISO week handles the
    # year-boundary edge case correctly, e.g. 31 Dec can belong to week 1
    # of the following ISO year).
    hourly["week_of_year"] = hourly.index.isocalendar().week.astype(int)

    season_map = {12: "WINTER", 1: "WINTER", 2: "WINTER",
                  3: "SPRING",  4: "SPRING",  5: "SPRING",
                  6: "SUMMER",  7: "SUMMER",  8: "SUMMER",
                  9: "AUTUMN", 10: "AUTUMN", 11: "AUTUMN"}
    hourly["season"] = hourly["month"].map(season_map)

    # -----------------------------------------------------------------
    # 3b. TriageCategory hourly breakdown: arrivals AND concurrent census
    # -----------------------------------------------------------------
    if include_triage and "TriageCategory" in df.columns:
        df["TriageCategory_filled"] = df["TriageCategory"].fillna("UNKNOWN")

        # Arrivals by triage category
        triage_counts = (
            df.groupby(["arrival_hour", "TriageCategory_filled"])
            .size()
            .unstack(fill_value=0)
        )
        triage_counts.columns = [f"arrivals_triage_{c}" for c in triage_counts.columns]
        triage_counts.index.name = "datetime"

        hourly = hourly.join(triage_counts, how="left")
        triage_cols = list(triage_counts.columns)
        hourly[triage_cols] = hourly[triage_cols].fillna(0).astype(int)

        unknown_cols = [c for c in triage_cols if c.endswith("_UNKNOWN")]
        print(f"\nTriageCategory hourly breakdown added: {triage_cols}")
        if unknown_cols:
            pct_all_unknown = 100 * (hourly[unknown_cols[0]] == hourly["arrivals"]).mean()
            print(f"  Hours where ALL arrivals are UNKNOWN triage: {pct_all_unknown:.1f}% "
                  f"(expected to be high pre-2017 - see caveat at top of file)")

        # -------------------------------------------------------------
        # 3c. Per-triage sweep-line: concurrent census by triage level
        # (Phase 1 of the triage-based staff allocation roadmap - see
        # conversation/meeting notes). Same +1 arrival / -1 departure /
        # cumsum(clip>=0) logic as the aggregate patients_present above
        # (section 2), just run separately per TriageCategory instead of
        # pooled, so downstream models can predict each acuity level's own
        # census rather than only the blended total.
        # -------------------------------------------------------------
        triage_departures = (
            df.groupby(["departure_hour", "TriageCategory_filled"])
            .size()
            .unstack(fill_value=0)
        )
        triage_departures.columns = [f"departures_triage_{c}" for c in triage_departures.columns]
        triage_departures.index.name = "datetime"

        hourly = hourly.join(triage_departures, how="left")
        departure_cols = list(triage_departures.columns)
        hourly[departure_cols] = hourly[departure_cols].fillna(0).astype(int)

        triage_levels = [c.replace("arrivals_triage_", "") for c in triage_cols]
        present_cols = []
        for level in triage_levels:
            a_col = f"arrivals_triage_{level}"
            d_col = f"departures_triage_{level}"
            p_col = f"patients_present_triage_{level}"
            hourly[p_col] = (hourly[a_col] - hourly[d_col]).cumsum().clip(lower=0)
            present_cols.append(p_col)

        print(f"\nTriageCategory concurrent census added: {present_cols}")
        print(hourly[present_cols].mean().round(1).rename("mean_present").to_string())

        # Sanity check: summing the per-triage census columns should equal
        # (approximately) the aggregate patients_present computed in section
        # 2 - the only source of drift would be the lower(0) clip kicking in
        # independently on an individual triage level's cumsum, which the
        # pooled total wouldn't hit at the same point. A large gap here
        # would indicate a bug in this stratified sweep-line, not just
        # floating-point noise.
        stratified_total = hourly[present_cols].sum(axis=1)
        max_abs_diff = (stratified_total - hourly["patients_present"]).abs().max()
        mean_abs_diff = (stratified_total - hourly["patients_present"]).abs().mean()
        print(f"  Sanity check vs aggregate patients_present: "
              f"max abs diff = {max_abs_diff}, mean abs diff = {mean_abs_diff:.4f}")

    # -----------------------------------------------------------------
    # 4. Merge staffing data onto hourly index
    # -----------------------------------------------------------------
    hourly["date"] = hourly.index.normalize()
    hourly = hourly.reset_index()           # push DatetimeIndex -> "datetime" column
    hourly = hourly.merge(full_staff_df, on="date", how="left")
    hourly = hourly.drop(columns=["date"])
    hourly = hourly.set_index("datetime")   # restore DatetimeIndex

    staffing_cols = ["avg_concurrent", "unique_staff_working", "staff_hours"]
    nulls_before = hourly["avg_concurrent"].isnull().sum()
    hourly[staffing_cols] = hourly[staffing_cols].ffill().bfill()
    nulls_after = hourly["avg_concurrent"].isnull().sum()
    print(f"\nStaffing nulls after merge: {nulls_before} -> {nulls_after} after forward-fill")

    # -----------------------------------------------------------------
    # 5. Admission-based load ratio (Meeting 5 - Alison O'Connor)
    # -----------------------------------------------------------------
    daily_admissions = (
        df.groupby(df["DATE"].dt.normalize())["Admitted"]
        .sum()
        .reset_index()
        .rename(columns={"DATE": "date", "Admitted": "daily_admissions"})
    )
    daily_admissions["date"] = pd.to_datetime(daily_admissions["date"])
    daily_admissions["admission_load_ratio"] = (
        daily_admissions["daily_admissions"] / ed_capacity
    ).round(4)

    print(f"\nDaily admissions computed: {len(daily_admissions):,} days")
    print(f"  Mean daily admissions    : {daily_admissions['daily_admissions'].mean():.1f}")
    print(f"  Mean admission load ratio: {daily_admissions['admission_load_ratio'].mean():.2f}")
    print(f"  Days with ratio > 1.0    : {(daily_admissions['admission_load_ratio'] > 1.0).sum():,} "
          f"({100*(daily_admissions['admission_load_ratio']>1.0).mean():.1f}% of days)")

    hourly["date"] = hourly.index.normalize()
    hourly = hourly.reset_index()
    hourly = hourly.merge(daily_admissions[["date", "daily_admissions", "admission_load_ratio"]],
                          on="date", how="left")
    hourly = hourly.drop(columns=["date"])
    hourly = hourly.set_index("datetime")
    hourly[["daily_admissions", "admission_load_ratio"]] = (
        hourly[["daily_admissions", "admission_load_ratio"]].ffill().bfill()
    )

    # -----------------------------------------------------------------
    # 6. Merge occupancy_at_arrival back onto patient records
    # -----------------------------------------------------------------
    occ_lookup = hourly["patients_present"].rename("occupancy_at_arrival")
    df["occupancy_at_arrival"] = df["arrival_hour"].map(occ_lookup)

    matched = df["occupancy_at_arrival"].notna().sum()
    print(f"\nPatients with occupancy_at_arrival matched: {matched:,} / {len(df):,}")

    df.to_csv(patient_output_path, index=False)
    print(f"Saved: {patient_output_path}")

    # -----------------------------------------------------------------
    # 7. Save hourly occupancy series
    # -----------------------------------------------------------------
    hourly.to_csv(hourly_output_path)
    print(f"Saved: {hourly_output_path}")
    print(f"\nFinal hourly_df shape: {hourly.shape}")
    print(f"Columns: {list(hourly.columns)}")

    return hourly, df


# ---------------------------------------------------------------------------
# BUILD: occupancy_with_triagecategory (new_patient_df)
# Output file names keep the "_with_triagecategory" suffix (see header note).
# ---------------------------------------------------------------------------

print("=" * 70)
print("BUILDING: occupancy_with_triagecategory (new_patient_df)")
print("=" * 70)

hourly_with_triagecategory, patients_with_triagecategory = build_hourly_occupancy(
    new_patient_df,
    hourly_output_path="../data/processed/hourly_occupancy_with_triagecategory.csv",
    patient_output_path="../data/processed/patient_with_occupancy_with_triagecategory.csv",
    include_triage=True,
)
