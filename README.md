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

`data/` and `old_dataset/` (an archived pre-TriageCategory copy of the whole
pipeline, kept for reproducibility) are intentionally not tracked in this
repo - see `.gitignore` and the **Data** section below. `plots/` (chart
images only, no patient data, ~75MB) *is* tracked, so the dashboard's EDA
Explorer view works on a public deployment with no extra setup.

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
CSVs alone run to ~2GB). To reproduce results locally, place the raw files
under `data/raw/` per the paths referenced in `src/data.py` /
`src/backfill_staff.py` and run the pipeline above - every intermediate
file gets regenerated.

## Publishing the dashboard

The dashboard (`dashboard/app.py`) has four views: **Overview** (last
pipeline-run metadata), **Dataset Overview** (live stats on the four
underlying datasets, with a thesis-figure fallback when `data/` isn't
present), **EDA Explorer** (browses the committed `plots/` images and works
on any deployment with no setup), and **Model Runner** (re-executes the
actual pipeline scripts live and therefore needs `data/` present on the
server - which isn't committed here, see **Data** above). To publish the
full dashboard, including Model Runner and live Dataset Overview stats,
without ever putting the dataset in git:

1. **Archive the data.** Zip your local `data/` folder (`data.zip`).
2. **Upload it to Google Drive**, then share it as *Anyone with the
   link -> Viewer*. Copy the file ID out of the share link:
   `drive.google.com/file/d/<FILE_ID>/view`.
3. **Push this repo to GitHub** (already connected: `origin` ->
   `github.com/VishnuPrakash01/ed-occupancy`). `data/` stays out of git via
   `.gitignore` - only code and `plots/` get pushed.
4. **Deploy on [Streamlit Community Cloud](https://streamlit.io/cloud)**:
   sign in with GitHub, "New app", point it at this repo and
   `dashboard/app.py`.
5. **Add the secret.** In the app's *Settings -> Secrets*, add:
   ```toml
   gdrive_data_file_id = "<FILE_ID from step 2>"
   ```
6. Deploy. On first load, `dashboard/app.py` detects `data/` is missing,
   downloads and extracts the archive from Google Drive using the secret
   above (one-time, a few minutes depending on connection), then reruns
   automatically. The dataset itself is never committed to git or visible
   in the public repo - only the deployed app instance can reach it, via
   the secret only you control.

If you'd rather not host the dataset at all, the EDA Explorer view alone
(no secret needed) still gives a public read-only browsing experience of
every plot in the pipeline.

## Current status

The thesis was submitted (14 August 2026) and successfully defended at viva
(24 August 2026). The pipeline, dashboard, and thesis chapters in this repo
reflect the final submitted version.

`MDs/Project_Memory.md` is the living tracker kept throughout the project -
decisions, completed experiments with real numbers, open action items, and
supervisor meeting outcomes are logged there chronologically, for anyone
wanting the full history behind the choices made in the final thesis.
