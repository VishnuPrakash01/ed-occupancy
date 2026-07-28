# ED Occupancy & Staffing Analytics — Master's Thesis

Reproducible pipeline for a master's thesis project (University Hospital
Limerick / HSE Mid West) that reconstructs hourly Emergency Department
occupancy from patient-level attendance records, merges in real staff-rota
data backfilled across 2014–2024, and trains XGBoost / Random Forest /
Lasso models to predict occupancy one hour ahead (plus, secondarily,
per-patient time-to-triage and time-to-clinician).

Primary result: **R² ≈ 0.91–0.92** predicting hourly ED occupancy one hour
ahead on a full unseen year (2024), holding up consistently across a
pre-pandemic/pandemic-onset split (2020) and a post-pandemic-recovery split
(2022–2024) as well.

## Repository structure

```
src/            Pipeline entry point + data loading/merging/feature engineering
  backfill_staff.py   Generate 2014-2024 staffing from the real Jul 2024-Jan 2025
                       rota + a 1.6% annual decay model
  data.py              Load and merge patient (TriageCategory) + staffing data
  features.py          Sweep-line hourly occupancy, trolley count, admission
                        load ratio, per-triage-level concurrent census
  preprocessing.py      Clean, engineer features, log-transform targets
  main.py               Runs the full pipeline end to end, in order

eda/            Exploratory data analysis scripts (run standalone or via main.py)

model/          One subfolder per experiment, each with xgboost_model.py /
                randomforest_model.py (+ hyperparameter sweeps, split
                comparisons where relevant):
  TTT&TTC_models/   Secondary targets: time-to-triage / time-to-clinician
  baseline/         Occupancy WITHOUT lag/rolling features (no-history floor);
                    now also has its own lasso_model.py (no-lag Lasso)
  occupancy/        PRIMARY model: occupancy WITH lag/rolling features
  lasso/            Sparse-model comparison: Lasso with alpha sweep, same
                    PRIMARY split/features as occupancy/
  covid19/          Same as occupancy/, pre-pandemic subset (test year 2020)
  post_covid19/     Same architecture, post-pandemic recovery test (2022-2024)
  triage_occupancy/ Per-triage-level concurrent census (staff-allocation prep)
  staffing_gap/     Required post-triage nursing reviews (EMEWS guideline) vs
                    actual staffing, PRIMARY test year 2024

utils.py        Shared helpers: save_plot(), evaluate(), time_split(),
                add_lag_roll_features() - used identically across every
                model/*/_data.py module, and section/table-printing helpers
                used by eda/.

docs/           Per-script documentation (purpose/inputs/outputs) - mirrors
                the src/ and eda/ (and partially model/) layout. Note: some
                of this predates the July 2026 TriageCategory dataset
                consolidation and hasn't been fully updated since.

MDs/            Thesis writing: chapter drafts, methodology notes, and
                Project_Memory.md (the running project log/status tracker -
                start there for full context on decisions and open items).
```

`data/`, `plots/`, and `old_dataset/` (an archived pre-TriageCategory copy
of the whole pipeline, kept for reproducibility) are intentionally not
tracked in this repo - see `.gitignore` and the **Data** section below.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; use .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

Developed against Python 3.14.5; see `requirements.txt` for exact package
versions.

## Running the pipeline

```bash
cd src
python main.py
```

This runs, in order: staffing backfill → data merge → feature engineering →
preprocessing → all EDA scripts → all model scripts (baseline, primary
occupancy, COVID-19 subset, post-COVID recovery, Lasso comparison,
hyperparameter sweeps + Rashomon-set analysis, triage-stratified census).
See the docstring at the top of `src/main.py` for the exact step-by-step
order and what each step does. Individual scripts under `eda/` and
`model/*/` can also be run standalone.

## Data

The raw synthetic patient dataset and real staff-rota extract aren't
included in this repo (not ours to redistribute, and the merged/processed
CSVs alone run to ~2GB). To reproduce results, place the raw files under
`data/raw/` per the paths referenced in `src/data.py` / `src/backfill_staff.py`
and run the pipeline above - every intermediate file gets regenerated.

## Current status / what's next

`MDs/Project_Memory.md` is the living tracker for this project - decisions,
completed experiments with real numbers, open action items, and supervisor
meeting outcomes are all logged there chronologically. Start there for
context on where things stand.
