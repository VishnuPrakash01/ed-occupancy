# backfill_staff.py

## Purpose

Real rota staffing data only covers Jul 2024–Jan 2025. This script builds a
full daily staffing series for 2014–2024 so every patient record in the
777k-row dataset can be matched to a staffing estimate, replicating a manual
Excel process the supervisor had used previously.

## Input

- `data/raw/staff_coverage_daily_aggregates.csv` — real rota data, 182 days
  (2024-07-08 to 2025-01-05).

## Output

- `data/generated/staff_coverage_backfilled.csv` — 4,018 rows (2014-01-01 to
  2024-12-31), columns: `date`, `year`, `day`, `avg_unique_staff`,
  `unique_staff_working`, `staff_hours`, `avg_concurrent`.

## What it does

1. Loads the real rota data and computes day-of-week averages for
   `unique_staff_working` (e.g. Monday averages 13.69 staff, Saturday/Sunday
   average 6.0).
2. Derives `staff_hours` (`unique_staff_working × 8`) and `avg_concurrent`
   (`unique_staff_working ÷ 3` on weekdays, `÷ 2` on weekends) — these are the
   hospital's original Excel formulas, replicated exactly.
3. Builds a full daily date range 2014-01-01 to 2024-12-31 and maps each
   date's day-of-week onto the corresponding base value from step 2.
4. Applies a 1.6% annual decay going backward from 2024:
   `decay_factor = 0.984 ^ (2024 - year)`, based on HSE's reported 1.6% annual
   ED staffing growth rate reversed to estimate earlier years.
5. Re-derives `unique_staff_working` and `staff_hours` as integers after
   decay is applied (they'd otherwise be fractional).

## Key decisions / caveats

- The decay/growth formula is symmetric: extending `full_dates` past 2024
  would apply *growth* instead of decay (the exponent's sign flips), so this
  script's formula could in principle project staffing forward past 2024
  without modification.
- Because this backfill is a **deterministic function of day-of-week and
  year**, staffing for 2014–2023 carries almost no independent variation —
  every Monday in a given year has (almost) the same staffing value. This
  matters downstream: any model trained on this backfilled staffing will
  struggle to learn a genuine staffing effect, since staffing is heavily
  confounded with day-of-week/year rather than varying independently of
  demand.
- `eda_backfilled_staffing.py` validates this backfill against the real rota
  data and finds only ~67.8% exact agreement on `unique_staff_working`,
  contradicting a "near-perfect agreement" claim in the thesis's methodology
  chapter — worth reconciling.

## Feeds into

`data.py` (loads this file as `full_staff_df` to build the full 2014–2024
patient+staffing merge) and `features.py` (loads it again to merge staffing
onto the hourly occupancy series).
