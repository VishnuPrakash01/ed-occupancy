# preprocessing.py

## Purpose

Cleans and engineers features for **two** independent datasets in one
script: the patient-level merge (for the baseline TTC/TTT models) and the
hourly occupancy series (for the occupancy/covid19 models).

## Inputs

- `data/merged/merged_patient_fullstaff_dataset.csv` (patient-level merge,
  from `data.py`).
- `staff_df`, imported from `data.py` (real rota, for validation).
- `data/processed/hourly_occupancy.csv` (from `features.py`).

## Outputs

- `data/processed/processed_merged_dataset.csv` — cleaned patient-level
  dataset, 777,176 rows × 28 columns.
- `data/processed/processed_hourly_occupancy.csv` — cleaned hourly occupancy
  dataset, 96,476 rows × 22 columns.

## What it does

### Part 1 — patient-level merge (steps 1–9)

1. Drops irrelevant columns (`AttendanceID`, `EdLocationName_token` — 45%
   null, redundant `day`/`year`).
2. **Staffing merge validation:** compares backfilled `avg_concurrent`
   against the real rota in the Jul 2024–Jan 2025 overlap window — finds
   ~67.2% exact match (i.e. the backfill diverges from real values even in
   its own anchor period).
3. **Time_bin validation:** checks `time_bin` (EARLY MORNING/MORNING/
   AFTERNOON/EVENING/NIGHT/LATE NIGHT) against the actual hour, flagging
   `time_bin_mismatch` — 13.29% of rows mismatch, mostly EVENING-labelled
   rows that are actually AFTERNOON by hour, and NIGHT rows that are
   actually EVENING.
4. Engineers `day_of_week`, `is_weekend`.
5. Engineers `daily_arrivals` (count of patients per calendar day) as an
   occupancy proxy.
6. Log-transforms `TTC_minutes`/`TTT_minutes` → `log_TTC_minutes`/
   `log_TTT_minutes` (both are heavily right-skewed).
7. Label-encodes all categorical columns (`time_bin`, `season`,
   `EdLocationName_base`, `PresentingComplaint_base`,
   `PresentingComplaint_token`, `day_of_week`) via sklearn's `LabelEncoder`,
   overwriting the columns in place with integer codes.
8. Saves `processed_merged_dataset.csv`.

### Part 2 — hourly occupancy (step 10, added later in the project)

1. Drops the fully-blank trailing row that `features.py` leaves.
2. Deduplicates timestamps (none found in practice).
3. Restores integer dtypes for count columns that the blank row upcast to
   `float64` on read (`arrivals`, `departures`, `net`, `patients_present`,
   `hour_of_day`, `day_of_week`, `month`, `year`, `is_weekend`,
   `unique_staff_working`, `staff_hours`, `daily_admissions`).
4. Label-encodes `season` and `day_name`, same convention as step 7 above.
5. Saves `processed_hourly_occupancy.csv`.

## Key decisions / caveats

- `LabelEncoder` assigns codes in **sorted order of unique values** — this
  is exploited elsewhere (`utils.py`'s `decode_label_encoded`) to
  reconstruct human-readable labels without needing to pickle the encoder
  objects.
- The 67.2% staffing match and 13.29% time_bin mismatch are both
  data-quality findings worth surfacing in the thesis, not silently
  swallowed — they're printed explicitly by this script.
- `label_encoders` (the fitted encoder dict from step 7) is built but not
  saved to disk; nothing currently depends on it existing after the script
  ends (previously imported by `model/baseline/*.py`, but those now read the
  saved CSV directly instead — see `model/baseline/xgboost_model.md`).

## Feeds into

`model/baseline/xgboost_model.py` and `randomforest_model.py` (read
`processed_merged_dataset.csv`); `model/occupancy/_data.py` and
`model/covid19/_data.py` (read `processed_hourly_occupancy.csv`);
`eda_full_merged.py` (reads `processed_merged_dataset.csv`).
