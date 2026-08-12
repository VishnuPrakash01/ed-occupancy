


"""
main.py - Pipeline entry point.

Project structure:
  src/    - data loading, preprocessing, features   (run from here)
  eda/    - exploratory data analysis plots, standalone scripts (run directly, or via this pipeline)
  model/  - TTT&TTC_models/, baseline/, primary_models/{occupancy,covid19,post_covid19,lasso}/,
            triage_occupancy/, staffing_gap/
            (each: xgboost_model.py + randomforest_model.py, standalone)

This pipeline runs against the raw patient dataset (with TriageCategory).

Pipeline order:
  0. backfill_staff.py  Generate full 2014-2024 staffing from rota + 1.6% decay
  1. data.py            Load and merge patient (TriageCategory) + staffing data
  2. features.py        Sweep-line hourly occupancy + trolley count + admission load ratio
  3. preprocessing.py   Clean, engineer features, log-transform targets
  4. eda/               eda_raw_patient_data, eda_raw_staffing,
                         eda_backfilled_staffing, eda_full_merged, eda_occupancy
  5. model/TTT&TTC_models/
                         XGBoost + Random Forest: TTC/TTT + log-transformed (secondary targets)
  6. model/baseline/     Occupancy model WITHOUT lag/rolling features (XGBoost + Random
                         Forest, t+1h occupancy, train 2014-22/val 2023/test 2024) - the
                         no-history floor case, for comparison against
                         model/primary_models/occupancy/
  7. model/primary_models/occupancy/    PRIMARY: full model WITH lag/rolling features
                         (XGBoost + Random Forest, t+1h occupancy, train 2014-22/val
                         2023/test 2024)
  8. model/primary_models/lasso/ Sparse-model comparison (Alison, meeting): Lasso with
                         alpha sweep, standardised features, same PRIMARY split as
                         primary_models/occupancy/
  9. model/primary_models/covid19/      Same as primary_models/occupancy/, pre-pandemic
                         subset: train 2014-18/val 2019/test 2020
  10. model/primary_models/post_covid19/ Same architecture, pre-pandemic train/val
                         (2014-18/2019), post-pandemic recovery test (2022-2024)
  11. model/triage_occupancy/ Phase 1 of the triage-based staff allocation roadmap:
                         predicts each TriageCategory level's OWN concurrent census
                         (patients_present_triage_<level>) instead of the blended
                         total - one XGBoost model per level, PRIMARY split. See
                         MDs/Project_Memory.md section 6 for how this relates (and
                         doesn't yet fully align) to the Literature Review chapter's
                         staffing-allocation framing.
  12. model/staffing_gap/    Phase 2: required post-triage nursing review workload
                         (EMEWS National Clinical Guideline No. 18 frequencies x
                         predicted per-triage-level census), PRIMARY test year 2024.
                         Reports required reviews/hour and nurse-FTE sensitivity
                         (required nurses = required reviews/hour x assumed
                         minutes-per-review, swept over 5/10/15/20 min - guideline
                         states no such duration, so this is an explicit assumption
                         range, not a derived figure), broken out per hour and per
                         triage level. Does NOT compare against actual staffing -
                         avg_concurrent is a clinician figure, not nursing-specific,
                         so it isn't a like-for-like benchmark (removed 2026-08-10).

Mismatch experiment:
  Set exclude_mismatches = True to re-run with time_bin_mismatch rows removed.
  (Currently a no-op for model/occupancy and model/covid19: the hourly file
  has no time_bin_mismatch column - that flag only exists in the
  patient-level processed_merged_dataset_with_triagecategory.csv used by
  model/TTT&TTC_models.)

Usage:
  cd src
  python main.py
"""

import sys
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
src_dir = project_root / "src"
eda_dir = project_root / "eda"
model_dir = project_root / "model"
logs_dir = project_root / "logs"

RANDOM_SEED = 42  # documentation only - see note below

REQUIRED_INPUT_FILES = [
    project_root / "data" / "raw" / "synthetic_dataset_student_20260713(in).csv",
    project_root / "data" / "raw" / "staff_coverage_daily_aggregates.csv",
]

src_steps = [
    ("backfill_staff.py", "Generate backfilled staffing 2014-2024 (1.6% annual decay)"),
    ("data.py",           "Load and merge patient (TriageCategory) + staffing datasets"),
    ("features.py",       "Sweep-line occupancy + trolley count + admission load ratio"),
    ("preprocessing.py",  "Preprocessing & feature engineering"),
]

eda_scripts = [
    ("raw_patient_data.py",     "EDA: raw synthetic patient data (TriageCategory dataset)"),
    ("raw_staffing.py",         "EDA: real rota staffing (Jul 2024-Jan 2025)"),
    ("backfilled_staffing.py",  "EDA: backfilled staffing 2014-2024"),
    ("full_merged.py",          "EDA: processed patient + staffing merge"),
    ("occupancy.py",            "EDA: hourly occupancy (primary modelling dataset)"),
]

model_scripts = [
    ("TTT&TTC_models/xgboost_model.py",      "TTT&TTC XGBoost: TTC/TTT with TriageCategory"),
    ("TTT&TTC_models/randomforest_model.py", "TTT&TTC Random Forest: TTC/TTT with TriageCategory"),
    ("baseline/occupancy/xgboost_model.py",      "Baseline XGBoost: t+1h occupancy WITHOUT lag/rolling features (train 2014-22/val 2023/test 2024)"),
    ("baseline/occupancy/randomforest_model.py", "Baseline Random Forest: t+1h occupancy WITHOUT lag/rolling features (train 2014-22/val 2023/test 2024)"),
    ("baseline/lasso/lasso_model.py",        "Baseline Lasso: t+1h occupancy WITHOUT lag/rolling features, alpha sweep, standardised features (train 2014-22/val 2023/test 2024)"),
    ("baseline/covid19/xgboost_model.py",      "Baseline XGBoost (no lag/rolling), COVID-19 split (train 2014-18/val 2019/test 2020)"),
    ("baseline/covid19/randomforest_model.py", "Baseline Random Forest (no lag/rolling), COVID-19 split (train 2014-18/val 2019/test 2020)"),
    ("baseline/post_covid19/xgboost_model.py",      "Baseline XGBoost (no lag/rolling), post-COVID split (train 2014-18/val 2019/test 2022-2024)"),
    ("baseline/post_covid19/randomforest_model.py", "Baseline Random Forest (no lag/rolling), post-COVID split (train 2014-18/val 2019/test 2022-2024)"),
    ("baseline/compare_splits.py", "Baseline (no lag/rolling): 3-way split comparison (PRIMARY vs COVID-19 vs post-COVID)"),
    ("primary_models/occupancy/xgboost_model.py",      "PRIMARY: XGBoost t+1h occupancy, full feature set with lag/rolling (train 2014-22/val 2023/test 2024)"),
    ("primary_models/occupancy/randomforest_model.py", "PRIMARY: Random Forest t+1h occupancy, full feature set with lag/rolling (train 2014-22/val 2023/test 2024)"),
    ("primary_models/lasso/lasso_model.py",        "Sparse-model comparison (Alison, meeting): Lasso with alpha sweep, standardised features, same PRIMARY split - reconciles LR's sparse-model framing with XGBoost/RF work"),
    ("primary_models/occupancy/xgboost_model_train2017.py", "Train-window check: XGBoost t+1h occupancy trained 2017-22 vs 2014-22 (resolves 2017-vs-2014 meeting discrepancy)"),
    ("primary_models/occupancy/hyperparameter_sweep.py", "Hyperparameter sweep: XGBoost max_depth x n_estimators grid (16 combos), Test R2/MAE heatmaps + best model persisted"),
    ("primary_models/covid19/xgboost_model.py",      "COVID-19 subset: XGBoost t+1h occupancy (train 2014-18/val 2019/test 2020)"),
    ("primary_models/covid19/randomforest_model.py", "COVID-19 subset: Random Forest t+1h occupancy (train 2014-18/val 2019/test 2020)"),
    ("primary_models/covid19/hyperparameter_sweep.py", "Hyperparameter sweep: XGBoost max_depth x n_estimators grid (16 combos), COVID-19 split"),
    ("primary_models/post_covid19/xgboost_model.py",      "Post-COVID recovery: XGBoost t+1h occupancy (train 2014-18/val 2019/test 2022-2024)"),
    ("primary_models/post_covid19/randomforest_model.py", "Post-COVID recovery: Random Forest t+1h occupancy (train 2014-18/val 2019/test 2022-2024)"),
    ("primary_models/occupancy/compare_splits.py", "Full model (with lag/rolling): 3-way split comparison (PRIMARY vs COVID-19 vs post-COVID), incl. gap vs baseline"),
    ("triage_occupancy/xgboost_model.py", "Phase 1 staff-allocation roadmap: XGBoost per-triage-level concurrent census (t+1h), all 6 levels, PRIMARY split"),
    ("staffing_gap/staffing_gap.py", "Phase 2 staff-allocation roadmap: required post-triage nursing review workload (EMEWS Guideline No. 18 x predicted census), PRIMARY test year 2024 - no staffing comparison"),
]

def validate_pipeline_inputs():
    """Fail fast: check raw inputs and every referenced script exist before running anything."""
    missing_inputs = [str(p) for p in REQUIRED_INPUT_FILES if not p.exists()]
    if missing_inputs:
        raise FileNotFoundError("Missing required input file(s):\n" + "\n".join(missing_inputs))

    all_scripts = (
        [src_dir / name for name, _ in src_steps]
        + [eda_dir / name for name, _ in eda_scripts]
        + [model_dir / rel for rel, _ in model_scripts]
    )
    missing_scripts = [str(p) for p in all_scripts if not p.exists()]
    if missing_scripts:
        raise FileNotFoundError("Missing pipeline script(s):\n" + "\n".join(missing_scripts))

    print(f"Input validation OK: {len(REQUIRED_INPUT_FILES)} raw file(s), {len(all_scripts)} script(s) found.")


def run_script(script_path, description, step_timings):
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    start = datetime.now()
    result = subprocess.run([sys.executable, str(script_path)], cwd=script_path.parent)
    elapsed = (datetime.now() - start).total_seconds()
    status = "ok" if result.returncode == 0 else "failed"
    print(f"[{status.upper()}] {description} - {elapsed:.1f}s")
    step_timings.append({
        "script": str(script_path.relative_to(project_root)),
        "description": description,
        "seconds": round(elapsed, 1),
        "status": status,
    })
    if result.returncode:
        raise RuntimeError(f"{script_path} failed")


def record_run_metadata(status, total_seconds, step_timings, run_started_at):
    metadata = {
        "timestamp": run_started_at.isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "dataset_file": REQUIRED_INPUT_FILES[0].name,
        "random_seed": RANDOM_SEED,
        "status": status,
        "total_duration_seconds": round(total_seconds, 1),
        "step_timings": step_timings,
    }
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_path = logs_dir / f"run_metadata_{run_started_at.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved run metadata: {out_path}")


if __name__ == "__main__":
    run_started_at = datetime.now()
    step_timings = []
    status = "failed"
    try:
        validate_pipeline_inputs()
        for name, desc in src_steps:
            run_script(src_dir / name, desc, step_timings)
        for name, desc in eda_scripts:
            run_script(eda_dir / name, desc, step_timings)
        for rel, desc in model_scripts:
            run_script(model_dir / rel, desc, step_timings)
        status = "complete"
    finally:
        total_seconds = (datetime.now() - run_started_at).total_seconds()
        record_run_metadata(status, total_seconds, step_timings, run_started_at)
        print(f"\n{'='*60}")
        print(f"Pipeline {status} in {total_seconds/60:.1f} min ({len(step_timings)} steps ran)")
        print(f"{'='*60}")