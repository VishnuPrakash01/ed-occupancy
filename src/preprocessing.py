import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from data import staff_df

merged_with_triage_path = "../data/merged/merged_patient_fullstaff_dataset_with_triagecategory.csv"
merged_with_triage_df = pd.read_csv(merged_with_triage_path, parse_dates=["DATE", "date"])

# ---------------------------------------------------------------------------
# CANONICAL TIME_BIN DEFINITION (agreed with Alison O'Connor)
# Applied verbatim as supplied, so time_bin is derived identically wherever
# this project needs it - replaces the earlier hand-derived expected_time_bin()
# guess (which was based on reverse-engineering the raw file's own labels,
# not an agreed definition). right=False -> bins are half-open [a, b), e.g.
# [-1, 3) covers hour 0-2 -> LATE NIGHT, [3, 7) covers hour 3-6 -> EARLY
# MORNING, and so on.
# ---------------------------------------------------------------------------
TIME_BIN_BINS = [-1, 3, 7, 12, 17, 21, 24]
TIME_BIN_LABELS = ["Late Night", "Early Morning", "Morning", "Afternoon", "Evening", "Night"]


def derive_time_bin_from_hour(hour_series: pd.Series, uppercase: bool = True) -> pd.Series:
    #### match the project time-bin definitions
    hours = pd.to_numeric(hour_series, errors="coerce")

    time_bin = pd.cut(
        hours,
        bins=TIME_BIN_BINS,
        labels=TIME_BIN_LABELS,
        right=False,
    )

    time_bin = pd.Series(time_bin, index=hour_series.index, name="time_bin")
    if uppercase:
        time_bin = time_bin.astype("object").where(time_bin.isna(), time_bin.astype(str).str.upper())

    return time_bin


# ---------------------------------------------------------------------------
# preprocessing.py
# Cleans and engineers features from the merged patient + staffing dataset
# (the raw patient dataset, with TriageCategory).
#
# Steps (preprocess_merged_dataset):
#   1. Drop irrelevant columns
#   1b. Handle missing values (drop rows with missing target, fill missing
#       categoricals with "UNKNOWN")
#   2. Derive canonical time_bin from hour (Alison's agreed definition) and
#      flag rows where the raw file's original time_bin disagrees
#   3. Engineer temporal features
#   4. Engineer occupancy rate
#   5. Log-transform target variables
#   6. Label-encode categoricals
#
# Output: processed_merged_dataset_with_triagecategory.csv - read by
# model/TTT&TTC_models/.
# ---------------------------------------------------------------------------


def preprocess_merged_dataset(df, output_path):
    processed_df = df.copy()

    # -----------------------------------------------------------------
    # 1. DROP IRRELEVANT COLUMNS
    # -----------------------------------------------------------------
    columns_to_drop = [
        "AttendanceID",
        "EdLocationName_token",   # 45% null, not useful
        "day",                    # redundant with day_of_week we engineer below
        "year",                   # redundant with year already present
    ]

    processed_df = processed_df.drop(
        columns=[col for col in columns_to_drop if col in processed_df.columns]
    )
    print(f"After dropping irrelevant columns: {processed_df.shape}")

    # -----------------------------------------------------------------
    # 1b. HANDLE MISSING VALUES
    # Genuine gaps in the raw patient dataset - not a bug, see data.py
    # section 1 / features.py header for why:
    #   TTC_minutes/TTT_minutes: can't train on a missing target -> drop row
    #   TriageCategory: missing pre-2017 (electronic capture started 2017)
    #   PresentingComplaint_base / EdLocationName_base: fill "UNKNOWN" so the
    #   gap is an explicit category rather than a silently dropped row
    # -----------------------------------------------------------------
    target_cols = ["TTC_minutes", "TTT_minutes"]
    rows_before = len(processed_df)
    processed_df = processed_df.dropna(subset=[c for c in target_cols if c in processed_df.columns])
    rows_dropped = rows_before - len(processed_df)
    if rows_dropped:
        print(f"Dropped {rows_dropped:,} rows with missing target (TTC_minutes/TTT_minutes) "
              f"({100*rows_dropped/rows_before:.2f}%)")

    fill_unknown_cols = ["TriageCategory", "PresentingComplaint_base", "EdLocationName_base"]
    for col in fill_unknown_cols:
        if col in processed_df.columns and processed_df[col].isnull().any():
            n_missing = processed_df[col].isnull().sum()
            processed_df[col] = processed_df[col].fillna("UNKNOWN")
            print(f"Filled {n_missing:,} missing {col} values with 'UNKNOWN' "
                  f"({100*n_missing/len(processed_df):.2f}%)")

    # -----------------------------------------------------------------
    # 2. STAFFING MERGE VALIDATION
    # Cross-check backfilled staffing values against the actual rota data
    # (staff_df, Jul 2024-Jan 2025) to confirm the merge is correct.
    #
    # NOTE: this is NOT expected to show near-100% agreement, and doesn't in
    # practice (~68%, verified against the real overlap window). The
    # backfilled avg_concurrent for a given date is the day-of-week AVERAGE
    # (a step function - every Monday gets the same value), while the real
    # rota's avg_concurrent varies day-to-day even within the same weekday
    # (e.g. one Monday can differ from the next). A lower match rate here is
    # therefore expected and does not indicate a merge bug - what this check
    # actually confirms is that the merge/rounding logic runs correctly and
    # that backfilled values sit in the right ballpark, not that they
    # reproduce each individual real day exactly.
    # -----------------------------------------------------------------
    overlap = staff_df.copy()
    overlap["date"] = pd.to_datetime(overlap["date"])

    check = processed_df[processed_df["date"].isin(overlap["date"])].merge(
        overlap[["date", "avg_concurrent"]],
        on="date",
        suffixes=("_backfilled", "_actual"),
    )

    if not check.empty:
        check["concurrent_match"] = (
            check["avg_concurrent_backfilled"].round(4) ==
            check["avg_concurrent_actual"].round(4)
        )
        match_pct = 100 * check["concurrent_match"].mean()
        print(f"\nStaffing merge validation (overlap period Jul 2024-Jan 2025):")
        print(f"  Rows in overlap : {len(check):,}")
        print(f"  avg_concurrent match: {match_pct:.1f}%")
        if match_pct < 100:
            print("  WARNING: some backfilled values differ from actual rota values.")
    else:
        print("\nStaffing merge validation: no overlap rows found — check date alignment.")

    # -----------------------------------------------------------------
    # 3. TIME_BIN: derive canonically, flag disagreement with the raw file
    # Alison's agreed bins (see derive_time_bin_from_hour above):
    #   LATE NIGHT    : 00-02
    #   EARLY MORNING : 03-06
    #   MORNING       : 07-11
    #   AFTERNOON     : 12-16
    #   EVENING       : 17-20
    #   NIGHT         : 21-23
    # The raw file's own time_bin column is kept as time_bin_raw for audit,
    # but time_bin itself is overwritten with the canonical derivation so
    # every downstream consumer (label encoding, models) uses the agreed
    # definition consistently, rather than whatever scheme the raw file
    # happened to encode.
    # -----------------------------------------------------------------
    processed_df["time_bin_raw"] = processed_df["time_bin"]
    processed_df["time_bin"] = derive_time_bin_from_hour(processed_df["hour"])

    mismatch_mask = processed_df["time_bin_raw"] != processed_df["time_bin"]
    n_mismatches = mismatch_mask.sum()
    pct_mismatches = 100 * n_mismatches / len(processed_df)

    print(f"\nTime_bin validation (raw file vs Alison's agreed definition):")
    print(f"  Total rows        : {len(processed_df):,}")
    print(f"  Mismatches        : {n_mismatches:,} ({pct_mismatches:.2f}%)")
    print(f"  time_bin now set to the canonical derivation; original raw value kept in time_bin_raw")

    if n_mismatches > 0:
        print("\n  Mismatch breakdown (time_bin_raw vs canonical time_bin):")
        breakdown = (
            processed_df[mismatch_mask]
            .groupby(["time_bin_raw", "time_bin"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        print(breakdown.to_string(index=False))

    # Adding mismatch flag as a feature
    processed_df["time_bin_mismatch"] = mismatch_mask.astype(int)

    # Droping the raw-value helper column (audit info stays in the printed
    # breakdown above / time_bin_mismatch flag - keeping time_bin_raw as a
    # feature would just duplicate the corrected time_bin almost exactly)
    processed_df = processed_df.drop(columns=["time_bin_raw"])

    # -----------------------------------------------------------------
    # 4. Day FEATURES
    # -----------------------------------------------------------------
    processed_df["day_of_week"] = processed_df["DATE"].dt.day_name()
    processed_df["is_weekend"]  = (processed_df["DATE"].dt.weekday >= 5).astype(int)

    print(f"\nDay features added: day_of_week, is_weekend")

    # -----------------------------------------------------------------
    # 5. OCCUPANCY RATE — daily arrivals proxy (Meeting 3)
    # Compute the number of patient arrivals per calendar day.
    # Used as a proxy for ED load/occupancy on that day.
    #
    # Why: ED occupancy is strongly correlated with hospital occupancy and delay
    # risk. More arrivals on a given day = higher pressure on staff resources.
    # -----------------------------------------------------------------
    daily_arrivals = (
        processed_df
        .groupby("date")
        .size()
        .reset_index(name="daily_arrivals")
    )

    processed_df = processed_df.merge(daily_arrivals, on="date", how="left")
    print(f"Occupancy proxy added: daily_arrivals (range {processed_df['daily_arrivals'].min()}–{processed_df['daily_arrivals'].max()})")

    # -----------------------------------------------------------------
    # 6. LOG-TRANSFORM TARGET VARIABLES
    # Raw TTC/TTT are heavily right-skewed; log1p stabilises variance.
    # -----------------------------------------------------------------
    processed_df["log_TTC_minutes"] = np.log1p(processed_df["TTC_minutes"])
    processed_df["log_TTT_minutes"] = np.log1p(processed_df["TTT_minutes"])

    print(f"\nLog-transformed targets: log_TTC_minutes, log_TTT_minutes")

    # -----------------------------------------------------------------
    # 7. LABEL-ENCODE CATEGORICAL COLUMNS
    # -----------------------------------------------------------------
    categorical_cols = processed_df.select_dtypes(include=["object", "category"]).columns
    # Exclude date columns from encoding
    date_like = [c for c in categorical_cols if "date" in c.lower() or "DATE" in c]
    categorical_cols = [c for c in categorical_cols if c not in date_like]

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        processed_df[col] = le.fit_transform(processed_df[col].astype(str))
        label_encoders[col] = le

    print(f"Label-encoded {len(categorical_cols)} categorical columns: {list(categorical_cols)}")

    # -----------------------------------------------------------------
    # 8. FINAL CHECKS
    # -----------------------------------------------------------------
    print(f"\nFinal dataset shape: {processed_df.shape}")
    print(f"Columns: {list(processed_df.columns)}")
    print(f"\nStaffing columns included: {[c for c in processed_df.columns if c in ['avg_unique_staff','unique_staff_working','staff_hours','avg_concurrent']]}")
    print(f"Nulls remaining:\n{processed_df.isnull().sum()[processed_df.isnull().sum() > 0]}")

    # -----------------------------------------------------------------
    # 9. SAVE
    # -----------------------------------------------------------------
    processed_df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")

    return processed_df, label_encoders


print("=" * 60)
print("PREPROCESSING MERGED DATASET (baseline TTC/TTT — with TriageCategory)")
print("=" * 60)
processed_df_with_triagecategory, label_encoders_with_triagecategory = preprocess_merged_dataset(
    merged_with_triage_df,
    "../data/processed/processed_merged_dataset_with_triagecategory.csv",
)

# ---------------------------------------------------------------------------
# 10. PREPROCESS HOURLY OCCUPANCY DATA (model/occupancy/, model/covid19/,
#     model/post_covid19/, model/triage_occupancy/). features.py writes
#     hourly_occupancy_with_triagecategory.csv directly, with no cleaning
#     pass - this mirrors the same drop/dedup/encode treatment used above
#     for the patient-level merge.
#
# Output: hourly_occupancy_with_triagecategory.csv -> processed_hourly_occupancy_with_triagecategory.csv
# ---------------------------------------------------------------------------

def preprocess_hourly_occupancy(hourly_path, output_path):
    print(f"\n{'='*60}")
    print(f"PREPROCESSING HOURLY OCCUPANCY DATA ({hourly_path})")
    print(f"{'='*60}")

    hourly_df = pd.read_csv(hourly_path, parse_dates=["datetime"])
    print(f"Loaded: {hourly_df.shape[0]:,} rows")

    # Drop fully-blank trailing row(s) (features.py leaves a trailing blank line)
    n_before = len(hourly_df)
    hourly_df = hourly_df.dropna(subset=["datetime"])
    print(f"Blank rows dropped: {n_before - len(hourly_df):,}")

    # Deduplicate timestamps, keep first occurrence
    n_dupes = hourly_df["datetime"].duplicated().sum()
    hourly_df = hourly_df.drop_duplicates(subset=["datetime"], keep="first")
    print(f"Duplicate timestamps removed: {n_dupes:,}")

    hourly_df = hourly_df.sort_values("datetime").reset_index(drop=True)

    # Restore integer dtypes (the blank trailing row upcast these to float64 on read)
    base_int_cols = [
        "arrivals", "departures", "net", "patients_present", "hour_of_day",
        "day_of_week", "month", "year", "is_weekend", "week_of_year",
        "unique_staff_working", "staff_hours", "daily_admissions",
    ]
    # arrivals_triage_* / departures_triage_* / patients_present_triage_* -
    # picked up automatically here (the latter two added by the Phase 1
    # per-triage sweep-line extension - see features.py section 3c)
    triage_int_cols = [c for c in hourly_df.columns if c.startswith("arrivals_triage_")]
    triage_departure_cols = [c for c in hourly_df.columns if c.startswith("departures_triage_")]
    triage_present_cols = [c for c in hourly_df.columns if c.startswith("patients_present_triage_")]
    occupancy_int_cols = [
        c for c in base_int_cols + triage_int_cols + triage_departure_cols + triage_present_cols
        if c in hourly_df.columns
    ]
    hourly_df[occupancy_int_cols] = hourly_df[occupancy_int_cols].astype(int)

    # Label-encode categoricals (season, day_name), same convention as step 7 above
    occupancy_categorical_cols = ["season", "day_name"]
    occupancy_label_encoders = {}
    for col in occupancy_categorical_cols:
        le = LabelEncoder()
        hourly_df[col] = le.fit_transform(hourly_df[col].astype(str))
        occupancy_label_encoders[col] = le
    print(f"Label-encoded: {occupancy_categorical_cols}")

    if triage_int_cols:
        print(f"TriageCategory arrival columns retained (numeric counts): {triage_int_cols}")
    if triage_departure_cols:
        print(f"TriageCategory departure columns retained (numeric counts): {triage_departure_cols}")
    if triage_present_cols:
        print(f"TriageCategory concurrent census columns retained (numeric counts): {triage_present_cols}")

    print(f"\nFinal hourly occupancy shape: {hourly_df.shape}")
    print(f"Nulls remaining:\n{hourly_df.isnull().sum()[hourly_df.isnull().sum() > 0]}")

    hourly_df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")

    return hourly_df, occupancy_label_encoders


processed_hourly_with_triagecategory_df, occupancy_with_triagecategory_label_encoders = preprocess_hourly_occupancy(
    "../data/processed/hourly_occupancy_with_triagecategory.csv",
    "../data/processed/processed_hourly_occupancy_with_triagecategory.csv",
)
