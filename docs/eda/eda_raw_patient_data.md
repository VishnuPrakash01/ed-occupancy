# eda_raw_patient_data.py

## Purpose

Exploratory analysis of the raw synthetic patient attendance data,
pre-cleaning — establishes baseline understanding of the 777k-row dataset
before any preprocessing is applied.

## Input

- `data/raw/synthetic_dataset_20260402(in).csv`.

## Output

Plots saved to `plots/eda/raw_patient_data/`:

1. `01_hoursined_raw_outliers.png` — `HoursinEd` distribution, clipped to
   200h, with the 48h cap marked.
2. `02_TTC_minutes_distribution.png` / `02_TTT_minutes_distribution.png` —
   raw and log1p distributions for both targets.
3. `03_patients_per_year.png` / `03_patients_per_month.png` — volume trends.
4. `04_presenting_complaints.png` — top 15 presenting complaints (bar).
5. `05_ed_zone_breakdown.png` — patient volume by `EdLocationName_base`.
6. `06_ttc_by_hour.png` (mean ± 95% CI, computed via `agg(["mean","sem"])`
   rather than seaborn's bootstrap CI, for speed on 777k rows) /
   `06_ttc_by_season.png`.
7. `07_correlation_matrix.png`.

## Key findings

- `HoursinEd` has extreme outliers (max 88,588 hours) — 1.80% of rows exceed
  the 48h cap applied later in `features.py`.
- Top presenting complaints: UNWELL ADULT (180,396), INJURY (119,045),
  ABDOMINAL PAIN (70,073).
- `EdLocationName_base` has 29 distinct values in practice, though only ~10
  are common (ZONE A, PAEDS, TRIAGE, ANP, ZONE B/C, RESUS,
  ACUTE_FLOORWAIT dominate; many others have single-digit counts).

## Key decisions / caveats

- Reads the **raw** file, not any processed/cleaned version — deliberately,
  since the point of this script is to characterize the data *before*
  cleaning decisions (like the 48h cap) are applied.
- Uses a manual `agg(["mean", "sem"])` + `1.96 * sem` confidence interval
  instead of seaborn's `errorbar=("ci", 95)`, which is a bootstrap and is
  too slow on 777k rows.

## Depends on

`utils.py` (`save_plot`, `section`, `subsection`, `missing_report`) via
a bare import (`from utils import ...`), after adding the project root to
`sys.path`. `eda/` lives at the project root as a standalone folder (not
part of the `src` package), so this works both
run directly (`python eda_raw_patient_data.py` from within `eda/`, e.g. from
PyCharm's Run button) and via `main.py`, which invokes it through
`subprocess` with `cwd=eda/`.
