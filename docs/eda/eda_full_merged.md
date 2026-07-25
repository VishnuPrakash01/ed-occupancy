# eda_full_merged.py

## Purpose

Exploratory analysis of the **cleaned, post-preprocessing** patient +
staffing merge — the dataset `model/baseline/*.py` actually trains on. This
corrects an earlier version of the pipeline's EDA, which read
pre-preprocessing data.

## Input

- `data/processed/processed_merged_dataset.csv` (from `preprocessing.py`).
- `data/raw/synthetic_dataset_20260402(in).csv` — read again, but only to
  recover the original (unencoded) `season` domain for decoding.

## Output

Plots saved to `plots/eda/full_merged/`:

1. `01_time_bin_mismatch.png` — bar chart of consistent vs mismatched
   `time_bin` rows (13.29% mismatch, computed in `preprocessing.py`).
2. `02_staffing_by_dow.png` — `avg_concurrent` by day of week (box plot).
3. `03_daily_arrivals_by_season.png` — `daily_arrivals` by season (box plot).
4. `04_correlation_matrix.png`.

## Key decisions / caveats

- `preprocessing.py` label-encodes `season` and `day_of_week` (among other
  columns) into integer codes before saving. This script **decodes them
  back to readable strings** for plotting, using
  `utils.py`'s `decode_label_encoded()`, which reconstructs sklearn's
  `LabelEncoder` mapping (`{i: v for i, v in enumerate(sorted(domain))}`)
  without needing the original fitted encoder object — it only needs the set
  of possible category values (the "domain"), recovered here from the raw
  CSV's `season` column.
- This decoding step is why the script re-reads the raw CSV at all — purely
  to get `season`'s domain, not to use any of its actual patient records.
- `daily_arrivals` by season and the correlation matrix were both added when
  this script was rewritten to point at the processed (not raw) dataset —
  they weren't in the original monolithic `eda.py`.

## Depends on

`utils.py` (`save_plot`, `section`, `subsection`, `missing_report`,
`decode_label_encoded`).
