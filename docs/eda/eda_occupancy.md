# eda_occupancy.py

## Purpose

Exploratory analysis of the primary modelling dataset — the hourly occupancy
series that `model/occupancy/` and `model/covid19/` both train on. The most
extensive of the five EDA scripts (12 sections, all kept per explicit
instruction to "keep all for now").

## Input

- `data/processed/hourly_occupancy.csv` (from `features.py` — note: the
  **raw**, not preprocessed, version; `processed_hourly_occupancy.csv` is
  what the models actually train on, but this EDA script was left pointed at
  the raw file — see caveats).

## Output

Plots saved to `plots/eda/occupancy/`, numbered 01–12:

1. `01_occupancy_distributions.png` — `patients_present` and
   `occupancy_rate_pct` distributions, 100% capacity line marked.
2. `02_occupancy_full_series_daily_mean.png` / `02_occupancy_zoomed_last_30d.png`
   — full 2014–2024 daily-mean trend, plus a zoomed last-30-days view.
3. `03_occupancy_by_hour_of_day.png` — diurnal pattern, mean ± 95% CI.
4. `04_occupancy_by_dow.png` — weekly pattern (box plot).
5. `05_occupancy_by_season.png` / `05_occupancy_trend_by_year.png` —
   seasonal and yearly patterns.
6. `07_admission_load_ratio_distribution.png` /
   `07_admission_load_ratio_by_year.png` — `admission_load_ratio`
   distribution and yearly trend.
7. `08_staffing_vs_occupancy.png` / `08_staffing_vs_occupancy_binned.png` —
   scatter and decile-binned view of `avg_concurrent` vs `patients_present`.
8. `09_autocorrelation.png` — autocorrelation of `patients_present` up to
   200 hours, with the model's chosen lags (1, 2, 4, 8, 24, 168h) marked —
   this plot is the empirical justification for those specific lag choices.
9. `10_rolling_mean_illustration.png` — 24h rolling mean over the last 14
   days.
10. `11_correlation_matrix.png`.
11. `12_summary_stats_table.png`.

(Numbering above matches the script's section comments, which run 1–12; note
section 6's plot files keep a `07_` prefix — a numbering artefact from when
an admission-pressure section between 6 and 7 was removed, see caveats.)

## Key findings

- Mean occupancy is **119% of the notional 57-bed capacity** — this ED is
  structurally over capacity most of the time, not occasionally: 81.4% of
  hours exceed 85%, 66.5% exceed 100%.
- Autocorrelation at the model's lags: 1h=0.969, 2h=0.916, 4h=0.761,
  8h=0.410, 24h=0.858, 168h=0.820 — very high at 1h and 24h/168h
  (daily/weekly seasonality), noticeably lower at 8h.
- Correlation with `patients_present`: `ed_only_patients` (0.890),
  `admitted_count`/`admission_rate` (0.752 each, before those columns were
  removed — see caveats), `available_capacity` (-0.752). `avg_concurrent`
  (staffing) correlates only 0.117 — one of the weakest predictors in the
  whole dataset.

## Key decisions / caveats

- A **data-staleness check** at the top of the script compares the loaded
  CSV's columns against an `expected_cols` set and warns if they don't
  match `features.py`'s current output schema — this caught the trolley
  sweep-line columns (`admitted_count`, `ed_only_patients`,
  `admission_rate`, `available_capacity`) being removed from `features.py`;
  the corresponding "Admission Pressure" plotting section (previously
  section 7) and the `admission_load_ratio` correlations quoted above that
  referenced those columns were removed from this script to match.
- This script reads `hourly_occupancy.csv` (raw), not
  `processed_hourly_occupancy.csv` (cleaned) — an intentional but debatable
  choice: EDA on the raw file shows the data before the blank-row-drop/
  dtype-restore/label-encoding cleanup, which can be a reasonable thing to
  want to see, but it means this script's output doesn't exactly mirror what
  the occupancy models train on (unlike `eda_full_merged.py`, which was
  deliberately pointed at the *processed* file for the patient-level data).
- Uses a manual `agg(["mean","sem"])` + `1.96 × sem` CI (not seaborn's
  bootstrap `errorbar`) for the diurnal-pattern plot, for speed on ~96k
  rows.

## Depends on

`utils.py` (`save_plot`, `save_table_as_image`, `section`, `subsection`,
`missing_report`).
