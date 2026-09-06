# Interactive Dashboard

`app.py` is a Streamlit dashboard for this thesis project. It doesn't change
any pipeline code - it just browses existing EDA plots and launches model
scripts as subprocesses, the same way `src/main.py` does.

## Launch

```
cd "D:\Masters\Project"
.venv\Scripts\activate
pip install streamlit
streamlit run dashboard/app.py
```

This opens the dashboard in your browser (usually http://localhost:8501).

## Sections

**Overview** - summary of the last full `src/main.py` pipeline run (from
`logs/run_metadata_*.json`), plus a description of the sections below.

**Dataset Overview** - one tab per underlying dataset (raw patient-level
attendances, real staff rota, backfilled staffing, and the merged hourly
dataset). Shows row/column counts, date range, missingness, and a preview,
computed live from `data/` when it's present; falls back to the known
figures from the thesis when `data/` isn't available (e.g. a public,
EDA-only deployment with no `gdrive_data_file_id` secret configured).

**EDA Explorer** - pick a dataset stage (raw patient data, staffing,
merged dataset, hourly occupancy) from a dropdown, then pick a specific plot
(or "Show all") from a second dropdown. Reads directly from `plots/eda/`, so
it only shows what's already been generated - run the EDA steps in
`src/main.py` first if a category looks empty.

**Model Runner** - pick a model category and script from two dropdowns
(mirrors the 23 scripts in `src/main.py`'s `model_scripts` list), then click
**Run Model**. This actually executes the script live in a subprocess,
streaming its console output as it trains. When it finishes, every file the
script itself reported saving (via its own `Saved: <path>` print statements)
is auto-detected and rendered: PNGs as images, CSVs as tables, JSON as
metadata.

A few things worth knowing:
- Most scripts finish in seconds to a couple of minutes. The
  Triage-Stratified Occupancy model takes about 30 minutes (it trains one
  model per triage level). Keep the browser tab open while a script runs.
- `baseline/compare_splits.py`, `occupancy/compare_splits.py`, and
  `staffing_gap/staffing_gap.py` read outputs from other scripts that need
  to have run first (noted in their dropdown description).
- Each script's last result stays visible for the rest of the browser
  session, even if you switch pages and come back.
