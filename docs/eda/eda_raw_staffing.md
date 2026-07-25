# eda_raw_staffing.py

## Purpose

Exploratory analysis of the real rota staffing data (Jul 2024–Jan 2025) —
the only period with genuine, observed staffing levels, and the source data
`backfill_staff.py` uses to project 2014–2024.

## Input

- `data/raw/staff_coverage_daily_aggregates.csv` — 182 days.

## Output

Plots saved to `plots/eda/raw_staffing/`:

1. `01_dow_baseline.png` — day-of-week average baseline for
   `unique_staff_working`, `staff_hours`, `avg_concurrent`, as **bar plots**
   (not box plots — explicit requirement, since the backfill downstream uses
   day-of-week means, not distributions).
2. `01_dow_baseline_table.png` — the same baseline as a rendered table image.

## Key findings

- Day-of-week averages: Monday highest (13.69 staff, 4.56 avg_concurrent),
  Saturday/Sunday lowest (6.0 staff, 3.0 avg_concurrent) — a clear weekday/
  weekend staffing drop that `backfill_staff.py` replicates exactly.
- `avg_concurrent` ranges 3.0–5.33 across the whole real-rota window.

## Key decisions / caveats

- Bar plots only, per explicit instruction — box plots would show
  within-day-of-week spread, but the point of this script is the baseline
  *mean* that the backfill formula actually uses, so a bar chart is more
  directly interpretable here.
- This is the **only** dataset in the whole project with genuinely
  independent staffing variation (not derived/backfilled) — see the caveat
  in `backfill_staff.md` about staffing confounding.

## Depends on

`utils.py` (`save_plot`, `save_table_as_image`, `section`, `subsection`,
`missing_report`).
