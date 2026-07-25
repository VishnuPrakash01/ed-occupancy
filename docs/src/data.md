# data.py

## Purpose

Loads the three primary data sources and produces two patient+staffing
merges: one against the real (sparse) rota data, and one against the full
backfilled staffing series.

## Inputs

- `data/raw/synthetic_dataset_20260402(in).csv` — 777,176 individual ED
  attendance records, 2014–2024 (the primary patient-level dataset).
- `data/raw/staff_coverage_daily_aggregates.csv` — real rota data, Jul
  2024–Jan 2025.
- `data/generated/staff_coverage_backfilled.csv` — output of
  `backfill_staff.py`, full 2014–2024 daily staffing.

## Outputs

- `data/merged/merged_patient_staff_data.csv` (`merged_actual_staff`) — all
  777,176 patient rows left-joined to the real rota on `date`. 94.5% of rows
  have null staffing columns (everything outside Jul 2024–Jan 2025) — kept as
  a validation reference, not used for modelling.
- `data/merged/merged_patient_fullstaff_dataset.csv` (`merged_full_staff_df`)
  — all patient rows left-joined to the backfilled staffing series. No
  nulls, since the backfill covers the full patient date range. This is the
  file `preprocessing.py` actually consumes.

## What it does

1. Loads the raw patient CSV, parses `DATE` (mixed format), derives a
   normalized `date` column for day-level joins.
2. Loads the real rota (`staff_df`) and the backfilled series
   (`full_staff_df`).
3. Merges patient data against each staffing source separately (left joins
   on `date`), printing coverage/null statistics for both.
4. Saves both merged datasets to `data/merged/`.

## Key decisions / caveats

- Both merges are left joins on `date` (day-level), so every patient row on
  a given day gets the *same* staffing value regardless of the hour they
  arrived — staffing granularity here is daily, not hourly (hourly variation
  only appears later, in `features.py`, via the `avg_concurrent` day-repeated
  value).
- `merged_actual_staff` is generated but not used by any downstream script in
  the current pipeline — it exists purely so `preprocessing.py`'s validation
  step (comparing backfilled vs actual `avg_concurrent` in the overlap
  window) has something to check against.

## Feeds into

`preprocessing.py` (reads `merged_patient_fullstaff_dataset.csv`) and
`features.py` (reads `patient_df` via `from data import patient_df`, and
re-reads `merged_patient_fullstaff_dataset.csv` directly for the daily
admissions calculation).
