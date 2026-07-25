# features.py

## Purpose

Builds the primary modelling dataset: an hourly time series of ED occupancy
(`patients_present`), computed from individual patient arrival/departure
timestamps via a sweep-line algorithm.

## Input

- `patient_df`, imported from `data.py` (the raw 777,176-row patient
  dataset).
- `data/merged/merged_patient_fullstaff_dataset.csv` — re-read directly for
  the daily admissions calculation (step 5).
- `data/generated/staff_coverage_backfilled.csv` — merged onto the hourly
  index in step 4.

## Output

- `data/processed/hourly_occupancy.csv` — 96,477 hourly rows (2014-01-01 to
  2025-01-02 19:00, including one trailing blank row — see caveats), columns:
  `arrivals`, `departures`, `net`, `patients_present`, `occupancy_rate_pct`,
  `hour_of_day`, `day_of_week`, `day_name`, `month`, `year`, `is_weekend`,
  `season`, `unique_staff_working`, `staff_hours`, `avg_concurrent`,
  `daily_admissions`, `admission_load_ratio`.
- `data/processed/patient_with_occupancy.csv` — the original patient records
  enriched with `occupancy_at_arrival` (how many patients were already
  present when each patient arrived).

## What it does

1. **Prepare patient data.** Caps `HoursinEd` at 48 hours (1.8% of rows
   exceed this — a synthetic-data artefact, some values reach 88,588 hours).
   Floors arrival/departure timestamps to the hour.
2. **Sweep-line.** Computes `arrivals` and `departures` per hour, builds a
   complete hourly index, and takes the cumulative sum of `(arrivals -
   departures)` to get `patients_present` at every hour — O(n), efficient
   for 777k rows. Derives `occupancy_rate_pct` as a percentage of the 57-bed
   ED capacity.
3. **Time features.** `hour_of_day`, `day_of_week` (ISO, 0=Mon), `day_name`,
   `month`, `year`, `is_weekend`, and `season` (mapped from month).
4. **Merge staffing.** Joins the backfilled daily staffing series onto the
   hourly index by date (so every hour of a given day gets that day's
   staffing value), forward/backward-filling ~0.05% boundary nulls.
5. **Admission-based load ratio.** Separately from the sweep-line, computes
   `daily_admissions` (count of `Admitted==1` patients per calendar day) and
   `admission_load_ratio = daily_admissions / 57` — a complementary daily
   inpatient-bed-pressure signal, distinct from the hourly
   `patients_present` sweep.
6. **Merge occupancy_at_arrival back onto patient records** for use in
   preprocessing, and saves both output files.

## Key decisions / caveats

- **ED_CAPACITY = 57** beds, per the HIQA 2025 Data Analysis Report (Table
  3.4). A separate HIQA May 2024 inspection figure of 82 refers to patients
  physically present at one inspection moment, not bed count — don't confuse
  the two.
- A **trolley/admitted-patient sweep-line** (tracking `admitted_count`,
  `ed_only_patients`, `admission_rate`, `available_capacity` separately from
  the main sweep) was removed from this script at the user's request. It's
  no longer computed or saved; `daily_admissions`/`admission_load_ratio`
  (step 5, a different and unrelated calculation) are unaffected and remain.
- The saved CSV has one fully-blank trailing row (all `NaN`, no timestamp) —
  a stray trailing newline in the output. This is cleaned up downstream in
  `preprocessing.py`, not here.
- Mean `occupancy_rate_pct` across the full series is ~119% — i.e. the
  sweep-line implies the ED is *structurally* over its nominal 57-bed
  capacity most of the time (81.4% of hours exceed 85%, 66.5% exceed 100%).

## Feeds into

`preprocessing.py` (cleans `hourly_occupancy.csv` into
`processed_hourly_occupancy.csv`) and `eda_occupancy.py` (reads the raw file
directly for descriptive EDA).
