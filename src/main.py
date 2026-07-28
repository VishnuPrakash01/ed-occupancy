


"""
main.py - Pipeline entry point.

Project structure:
  src/    - data loading, preprocessing, features   (run from here)
  eda/    - exploratory data analysis plots, standalone scripts (run directly, or via this pipeline)
  model/  - TTT&TTC_models/, baseline/, occupancy/, covid19/, post_covid19/,
            triage_occupancy/, lasso/, staffing_gap/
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
                         no-history floor case, for comparison against model/occupancy/
  7. model/occupancy/    PRIMARY: full model WITH lag/rolling features (XGBoost + Random
                         Forest, t+1h occupancy, train 2014-22/val 2023/test 2024)
  8. model/lasso/        Sparse-model comparison (Alison, meeting): Lasso with alpha
                         sweep, standardised features, same PRIMARY split as occupancy/
  9. model/covid19/      Same as occupancy/, pre-pandemic subset:
                         train 2014-18/val 2019/test 2020
  10. model/post_covid19/ Same architecture, pre-pandemic train/val (2014-18/2019),
                         post-pandemic recovery test (2022-2024)
  11. model/triage_occupancy/ Phase 1 of the triage-based staff allocation roadmap:
                         predicts each TriageCategory level's OWN concurrent census
                         (patients_present_triage_<level>) instead of the blended
                         total - one XGBoost model per level, PRIMARY split. See
                         MDs/Project_Memory.md section 6 for how this relates (and
                         doesn't yet fully align) to the Literature Review chapter's
                         staffing-allocation framing.
  12. model/staffing_gap/    Phase 2: required post-triage nursing reviews (EMEWS
                         National Clinical Guideline No. 18 frequencies x actual
                         per-triage-level census) vs actual staffing (avg_concurrent),
                         PRIMARY test year 2024, real vs backfilled staffing split out.
                         Also: nurse-FTE sensitivity analysis (required nurses =
                         required reviews/hour x assumed minutes-per-review, swept
                         over 5/10/15/20 min - guideline states no such duration, so
                         this is an explicit assumption range, not a derived figure),
                         broken out per hour and per triage level.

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

import importlib, sys, os, subprocess

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
eda_dir = os.path.join(project_root, "eda")
model_dir = os.path.join(project_root, "model")

# toggle this to compare model performance with vs without mismatches
exclude_mismatches = False   # True = remove time_bin_mismatch rows before modelling
os.environ["EXCLUDE_MISMATCHES"] = str(exclude_mismatches)

src_steps = [
    ("backfill_staff", "Generate backfilled staffing 2014-2024 (1.6% annual decay)"),
    ("data",           "Load and merge patient (TriageCategory) + staffing datasets"),
    ("features",       "Sweep-line occupancy + trolley count + admission load ratio"),
    ("preprocessing",  "Preprocessing & feature engineering"),
]

eda_scripts = [
    ("eda_raw_patient_data.py",     "EDA: raw synthetic patient data (TriageCategory dataset)"),
    ("eda_raw_staffing.py",         "EDA: real rota staffing (Jul 2024-Jan 2025)"),
    ("eda_backfilled_staffing.py",  "EDA: backfilled staffing 2014-2024"),
    ("eda_full_merged.py",          "EDA: processed patient + staffing merge"),
    ("eda_occupancy.py",            "EDA: hourly occupancy (primary modelling dataset)"),
]

model_scripts = [
    ("TTT&TTC_models/xgboost_model.py",      "TTT&TTC XGBoost: TTC/TTT with TriageCategory"),
    ("TTT&TTC_models/randomforest_model.py", "TTT&TTC Random Forest: TTC/TTT with TriageCategory"),
    ("baseline/xgboost_model.py",      "Baseline XGBoost: t+1h occupancy WITHOUT lag/rolling features (train 2014-22/val 2023/test 2024)"),
    ("baseline/randomforest_model.py", "Baseline Random Forest: t+1h occupancy WITHOUT lag/rolling features (train 2014-22/val 2023/test 2024)"),
    ("baseline/lasso_model.py",        "Baseline Lasso: t+1h occupancy WITHOUT lag/rolling features, alpha sweep, standardised features (train 2014-22/val 2023/test 2024)"),
    ("baseline/xgboost_model_covid19.py",      "Baseline XGBoost (no lag/rolling), COVID-19 split (train 2014-18/val 2019/test 2020)"),
    ("baseline/randomforest_model_covid19.py", "Baseline Random Forest (no lag/rolling), COVID-19 split (train 2014-18/val 2019/test 2020)"),
    ("baseline/xgboost_model_postcovid19.py",      "Baseline XGBoost (no lag/rolling), post-COVID split (train 2014-18/val 2019/test 2022-2024)"),
    ("baseline/randomforest_model_postcovid19.py", "Baseline Random Forest (no lag/rolling), post-COVID split (train 2014-18/val 2019/test 2022-2024)"),
    ("baseline/compare_splits.py", "Baseline (no lag/rolling): 3-way split comparison (PRIMARY vs COVID-19 vs post-COVID)"),
    ("occupancy/xgboost_model.py",      "PRIMARY: XGBoost t+1h occupancy, full feature set with lag/rolling (train 2014-22/val 2023/test 2024)"),
    ("occupancy/randomforest_model.py", "PRIMARY: Random Forest t+1h occupancy, full feature set with lag/rolling (train 2014-22/val 2023/test 2024)"),
    ("lasso/lasso_model.py",        "Sparse-model comparison (Alison, meeting): Lasso with alpha sweep, standardised features, same PRIMARY split - reconciles LR's sparse-model framing with XGBoost/RF work"),
    ("occupancy/xgboost_model_train2017.py", "Train-window check: XGBoost t+1h occupancy trained 2017-22 vs 2014-22 (resolves 2017-vs-2014 meeting discrepancy)"),
    ("occupancy/hyperparameter_sweep.py", "Hyperparameter sweep: XGBoost max_depth x n_estimators grid (16 combos), Test R2/MAE heatmaps + best model persisted"),
    ("covid19/xgboost_model.py",      "COVID-19 subset: XGBoost t+1h occupancy (train 2014-18/val 2019/test 2020)"),
    ("covid19/randomforest_model.py", "COVID-19 subset: Random Forest t+1h occupancy (train 2014-18/val 2019/test 2020)"),
    ("covid19/hyperparameter_sweep.py", "Hyperparameter sweep: XGBoost max_depth x n_estimators grid (16 combos), COVID-19 split"),
    ("post_covid19/xgboost_model.py",      "Post-COVID recovery: XGBoost t+1h occupancy (train 2014-18/val 2019/test 2022-2024)"),
    ("post_covid19/randomforest_model.py", "Post-COVID recovery: Random Forest t+1h occupancy (train 2014-18/val 2019/test 2022-2024)"),
    ("occupancy/compare_splits.py", "Full model (with lag/rolling): 3-way split comparison (PRIMARY vs COVID-19 vs post-COVID), incl. gap vs baseline"),
    ("triage_occupancy/xgboost_model.py", "Phase 1 staff-allocation roadmap: XGBoost per-triage-level concurrent census (t+1h), all 6 levels, PRIMARY split"),
    ("staffing_gap/staffing_gap.py", "Phase 2 staff-allocation roadmap: required post-triage nursing reviews (EMEWS Guideline No. 18) vs actual staffing, PRIMARY test year 2024"),
]

if __name__ == "__main__":
    for module_name, description in src_steps:
        print(f"\n{'='*60}")
        print(f"STEP: {description}")
        print(f"{'='*60}")
        try:
            importlib.import_module(module_name)
        except Exception as e:
            print(f"ERROR in {module_name}: {e}")
            sys.exit(1)

    for script_name, description in eda_scripts:
        print(f"\n{'='*60}")
        print(f"STEP: {description}")
        print(f"{'='*60}")
        result = subprocess.run([sys.executable, os.path.join(eda_dir, script_name)], cwd=eda_dir)
        if result.returncode != 0:
            print(f"ERROR in {script_name}")
            sys.exit(1)

    for script_rel_path, description in model_scripts:
        print(f"\n{'='*60}")
        print(f"STEP: {description}")
        print(f"{'='*60}")
        script_path = os.path.join(model_dir, *script_rel_path.split("/"))
        result = subprocess.run([sys.executable, script_path], cwd=os.path.dirname(script_path))
        if result.returncode != 0:
            print(f"ERROR in {script_rel_path}")
            sys.exit(1)

    print(f"\n{'='*60}")
    print("Pipeline complete.")
    print(f"{'='*60}")
