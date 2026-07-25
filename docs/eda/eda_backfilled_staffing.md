# eda_backfilled_staffing.py

## Purpose

Exploratory analysis of the full 2014–2024 backfilled staffing series, and
validation of that backfill against the real rota data in their overlap
window.

## Inputs

- `data/generated/staff_coverage_backfilled.csv` (from `backfill_staff.py`).
- `data/raw/staff_coverage_daily_aggregates.csv` (real rota, for
  validation).

## Output

Plots saved to `plots/eda/backfilled_staffing/`:

1. `01_staffing_distribution.png` — distribution of `unique_staff_working`
   only (not all four staffing columns — the other three are near-linear
   transforms of this one, so only one distribution is informative).
2. `02_decay_trend_by_year.png` — mean `unique_staff_working` by year,
   2014–2024.
3. `03_backfill_validation_overlay.png` — real vs backfilled
   `unique_staff_working` overlaid on the overlap window (Jul 2024–Jan
   2025).

## Key findings

- Yearly trend: 9.15 staff (2014) rising to 10.87 (2024) — consistent with
  the 1.6% annual growth assumption.
- **Validation result: only 67.8% exact match** between backfilled and real
  `unique_staff_working` in the overlap window (177 overlapping rows). This
  is a materially important finding — a supervisor-facing methodology
  chapter claim of "near-perfect agreement" between the backfill and real
  data does not hold up against this comparison and should be revisited.

## Key decisions / caveats

- Validates against `unique_staff_working` specifically (not
  `avg_concurrent`, which was the original implementation) — per explicit
  instruction, since `unique_staff_working` is the more direct, less-derived
  quantity to compare.
- The <100% match is expected in principle (the backfill is a day-of-week
  average, not a day-specific real value — some daily variation is
  unavoidably lost) but 67.8% is low enough to be worth flagging rather than
  treating as "near-perfect."

## Depends on

`utils.py` (`save_plot`, `section`, `subsection`, `missing_report`).
