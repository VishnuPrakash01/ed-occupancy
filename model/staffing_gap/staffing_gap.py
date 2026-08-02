import os
import sys
import json

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import save_plot, save_table_as_image

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# model/staffing_gap/staffing_gap.py
#
# Follow-up item #3 from the 21 July 2026 supervisor meeting: "infer staff
# allocation" - compare the theoretical (guideline-recommended) nursing
# review workload against actual staffing levels. This was blocked until
# the Department of Health's vital-sign-monitoring-frequency guidelines
# arrived (28 July 2026 upload); see MDs/Project_Memory.md for the full
# extraction. This script turns that into a real, per-hour calculation
# rather than the one-off mean-based estimate done by hand earlier.
#
# Source: "Emergency Medicine Early Warning System (EMEWS): NCEC National
# Clinical Guideline No. 18", Department of Health (Ireland), October 2018,
# Section 2.9.1 / Figure 2 - Post-Triage Emergency Nursing Review frequency
# by Manchester Triage System (MTS) category:
#   Triage 1 - excluded (1:1 resuscitation care)
#   Triage 2 - every 10 minutes  -> 6.0 reviews/hour
#   Triage 3 - hourly            -> 1.0 review/hour
#   Triage 4 - every 2 hours     -> 0.5 reviews/hour
#   Triage 5 - excluded (no routine review)
# These are the guideline's literal stated frequencies - not an assumption
# and not fitted from data. The guideline does NOT state an average
# minutes-per-review duration, so this script does NOT attempt to convert
# required reviews into a nurse-FTE requirement - see the "what this is
# not" note in the docstring below and in the saved meta.json.
#
# What this computes: for every hour of the PRIMARY test year (2024),
# required reviews/hour = the Phase 1 census model's PREDICTED (1-hour-ahead,
# out-of-sample) patients_present_triage_<level> x the guideline frequency
# above, summed over levels 2-4 - i.e. this is a genuinely forward-looking
# staffing-planning figure driven by model/triage_occupancy/xgboost_model.py's
# own forecasts, not a re-statement of already-known historical census. That
# is compared against avg_concurrent - the ED's actual total staffing figure
# (all roles, real for the Jul-Dec 2024 rota-overlap window per Chapter 3
# Section 3.2, backfilled via the 1.6% decay model for Jan-Jun 2024, and not
# itself predicted anywhere in this pipeline) - as a reviews-required-per-
# staff-member-on-duty ratio. A validation section further down compares this
# predicted-based figure against the same calculation run on the ACTUAL
# census (also saved in the predictions CSVs) to show how much the forecast
# diverges from ground truth, using the per-level Test R2 already reported in
# Project_Memory.md (triage 2: 0.861, triage 3: 0.888, triage 4: 0.670).
#
# What this is NOT: avg_concurrent counts all ED staff on duty, not
# nursing staff specifically. The guideline (re-checked in full, all 152
# pages, 28 July 2026) never states a minutes-per-review duration - Section
# 2.6.1 notes Phase 2 testing "identified" this figure but never discloses
# its value, and the Appendix 8 Budget Impact Analysis gives national WTE
# coverage options (24/7 vs 16hr vs partial), not a per-review time. So no
# single "nurses required" figure can be derived from the guideline alone.
#
# Nurse-FTE SENSITIVITY analysis (added per user request, 28 July 2026):
# rather than inventing one minutes-per-review number, required nurses is
# computed across a labelled range of ASSUMED durations (5/10/15/20 min per
# review) - required_nurses = required_reviews_per_hour x (assumed_minutes /
# 60). Every output below is explicitly tagged with its assumed duration so
# nothing is presented as a single derived fact. These assumptions are NOT
# sourced from the EMEWS guideline and should be validated against a real
# nursing-workload figure (e.g. from Alison, or a time-motion study) before
# being used as a thesis claim - see the caveat in meta.json.
#
# Requires:
#   - data/models/triage_occupancy/triage_occupancy_predictions_2024_xgboost_
#     triage{2.0,3.0,4.0}.csv - the Phase 1 XGBoost per-triage-level census
#     model's saved 1-hour-ahead PREDICTIONS (run model/triage_occupancy/
#     xgboost_model.py first if these don't exist). Each file carries both
#     "predicted" and "actual" columns for the 2024 test year - "predicted"
#     drives the main calculation below, "actual" is kept for validation.
#   - data/processed/processed_hourly_occupancy_with_triagecategory.csv, for
#     avg_concurrent and calendar columns only (staffing isn't a modelled
#     target anywhere in this pipeline, so it's used as-is).

plot_dir = os.path.join(project_root, "plots", "staffing_gap")
data_path = os.path.join(project_root, "data", "processed", "processed_hourly_occupancy_with_triagecategory.csv")
models_dir = os.path.join(project_root, "data", "models", "staffing_gap")
os.makedirs(models_dir, exist_ok=True)

test_year = 2024

# Real ROTA overlap window (Chapter 3, Section 3.2): 8 July 2024 - 5 Jan 2025.
# Only the 2024 portion of that window falls inside the PRIMARY test year.
real_staffing_start = pd.Timestamp("2024-07-08")

# EMEWS-stated reviews/hour by triage level (see header comment for source).
REVIEWS_PER_HOUR = {
    "2.0": 6.0,   # every 10 min
    "3.0": 1.0,   # hourly
    "4.0": 0.5,   # every 2 hours
}

triage_pred_dir = os.path.join(project_root, "data", "models", "triage_occupancy")

pred = None
for lvl in REVIEWS_PER_HOUR:
    pred_path = os.path.join(
        triage_pred_dir, f"triage_occupancy_predictions_{test_year}_xgboost_triage{lvl}.csv"
    )
    if not os.path.exists(pred_path):
        raise FileNotFoundError(
            f"Missing {pred_path}. Run model/triage_occupancy/xgboost_model.py first "
            f"(Phase 1 per-triage-level census model) - this script runs off its saved predictions."
        )
    p = pd.read_csv(pred_path, parse_dates=["datetime"]).set_index("datetime")
    p = p[["actual", "predicted"]].rename(
        columns={"actual": f"actual_triage_{lvl}", "predicted": f"predicted_triage_{lvl}"}
    )
    pred = p if pred is None else pred.join(p, how="inner")

hourly = pd.read_csv(data_path, index_col="datetime", parse_dates=True)
context_cols = ["year", "hour_of_day", "avg_concurrent"]
missing = [c for c in context_cols if c not in hourly.columns]
if missing:
    raise KeyError(f"Missing columns {missing} in {data_path}.")

df = pred.join(hourly[context_cols], how="left")
df = df[df["year"] == test_year].copy()
print(f"\nLoaded {len(df):,} hours of PREDICTED (1-hour-ahead) per-triage-level census "
      f"for test year {test_year}, from model/triage_occupancy/xgboost_model.py")

df["is_real_staffing"] = df.index >= real_staffing_start
n_real = int(df["is_real_staffing"].sum())
print(f"  {n_real:,} hours ({n_real / 24:.0f} days) use REAL rota staffing (>= {real_staffing_start.date()})")
print(f"  {len(df) - n_real:,} hours use BACKFILLED staffing (1.6%/yr decay model, Chapter 3 Section 3.2)")

# Required reviews per hour, per triage level and total - driven by the
# model's PREDICTED census (clipped at 0: a regression forecast for a
# near-zero true count can dip slightly negative, which isn't physically
# valid - in practice no negative predictions occur in this run, see below).
# The "_actual" companion columns re-run the same calculation on the real
# ground-truth census, kept purely for the validation check below.
for lvl, freq in REVIEWS_PER_HOUR.items():
    df[f"required_reviews_triage_{lvl}"] = df[f"predicted_triage_{lvl}"].clip(lower=0) * freq
    df[f"required_reviews_triage_{lvl}_actual"] = df[f"actual_triage_{lvl}"] * freq

required_cols_out = [f"required_reviews_triage_{lvl}" for lvl in REVIEWS_PER_HOUR]
actual_required_cols_out = [f"required_reviews_triage_{lvl}_actual" for lvl in REVIEWS_PER_HOUR]
df["total_required_reviews"] = df[required_cols_out].sum(axis=1)
df["total_required_reviews_actual"] = df[actual_required_cols_out].sum(axis=1)

# Reviews required per staff member on duty (all roles - see caveat above)
df["reviews_per_staff"] = df["total_required_reviews"] / df["avg_concurrent"].replace(0, np.nan)

# --- Validation: how much does using the PREDICTED census move the
# required-reviews figure relative to using the actual, known census? ---
req_mae = (df["total_required_reviews"] - df["total_required_reviews_actual"]).abs().mean()
req_actual_mean = df["total_required_reviews_actual"].mean()
req_corr = df["total_required_reviews"].corr(df["total_required_reviews_actual"])
print(f"\nValidation - predicted-based vs actual-based total required reviews/hour:")
print(f"  MAE: {req_mae:.2f} reviews/hr ({req_mae / req_actual_mean * 100:.1f}% of the actual-based mean {req_actual_mean:.2f})")
print(f"  Correlation: {req_corr:.3f}")

# --- Nurse-FTE sensitivity analysis (ASSUMPTION-based - see header caveat) ---
# required_nurses = required_reviews_per_hour x (assumed_minutes_per_review / 60)
# i.e. total nurse-minutes needed that hour, converted to concurrent FTEs.
# None of these durations come from the EMEWS guideline - they are a labelled
# sensitivity range standing in for the missing figure, not a single answer.
SENSITIVITY_MINUTES_PER_REVIEW = [5, 10, 15, 20]

nurse_total_cols = []
nurse_level_cols = {lvl: [] for lvl in REVIEWS_PER_HOUR}
for m in SENSITIVITY_MINUTES_PER_REVIEW:
    total_col = f"required_nurses_{m}min_total"
    df[total_col] = df["total_required_reviews"] * m / 60.0
    nurse_total_cols.append(total_col)
    for lvl in REVIEWS_PER_HOUR:
        lvl_col = f"required_nurses_{m}min_triage_{lvl}"
        df[lvl_col] = df[f"required_reviews_triage_{lvl}"] * m / 60.0
        nurse_level_cols[lvl].append(lvl_col)

# --- Summary stats: full year, and split by real vs backfilled staffing ---
def summarise(sub, label):
    row = {
        "Segment": label,
        "n_hours": len(sub),
        "Mean required reviews/hr": round(sub["total_required_reviews"].mean(), 2),
        "Mean actual staff": round(sub["avg_concurrent"].mean(), 2),
        "Mean reviews/staff": round(sub["reviews_per_staff"].mean(), 2),
        "Max reviews/staff": round(sub["reviews_per_staff"].max(), 2),
    }
    return row

summary_rows = [
    summarise(df, f"Full {test_year} test year"),
    summarise(df[df["is_real_staffing"]], "Real rota staffing (Jul-Dec 2024)"),
    summarise(df[~df["is_real_staffing"]], "Backfilled staffing (Jan-Jun 2024)"),
]
summary_df = pd.DataFrame(summary_rows).set_index("Segment")

print(f"\n{'='*70}")
print("STAFFING GAP SUMMARY (required post-triage nursing reviews vs actual staff)")
print(f"{'='*70}")
print(summary_df.to_string())

# --- Breakdown by triage level (mean required reviews/hour contribution) ---
level_means = {lvl: df[f"required_reviews_triage_{lvl}"].mean() for lvl in REVIEWS_PER_HOUR}
print(f"\nMean required reviews/hour by triage level: "
      + ", ".join(f"triage {lvl}: {v:.1f}" for lvl, v in level_means.items()))

# --- Nurse-FTE sensitivity summary: mean required nurses by segment x assumed duration ---
def summarise_nurses(sub, label):
    row = {"Segment": label, "Mean actual staff": round(sub["avg_concurrent"].mean(), 2)}
    for m in SENSITIVITY_MINUTES_PER_REVIEW:
        row[f"Required nurses @ {m}min/review"] = round(sub[f"required_nurses_{m}min_total"].mean(), 2)
    return row

nurse_summary_rows = [
    summarise_nurses(df, f"Full {test_year} test year"),
    summarise_nurses(df[df["is_real_staffing"]], "Real rota staffing (Jul-Dec 2024)"),
    summarise_nurses(df[~df["is_real_staffing"]], "Backfilled staffing (Jan-Jun 2024)"),
]
nurse_summary_df = pd.DataFrame(nurse_summary_rows).set_index("Segment")

print(f"\n{'='*70}")
print("NURSE-FTE SENSITIVITY (ASSUMPTION-based - durations not from the EMEWS guideline)")
print(f"{'='*70}")
print(nurse_summary_df.to_string())

# --- Nurse-FTE sensitivity by triage level (mean required nurses, per level x duration) ---
level_nurse_rows = []
for lvl in REVIEWS_PER_HOUR:
    row = {"Triage level": lvl}
    for m in SENSITIVITY_MINUTES_PER_REVIEW:
        row[f"Required nurses @ {m}min/review"] = round(df[f"required_nurses_{m}min_triage_{lvl}"].mean(), 2)
    level_nurse_rows.append(row)
level_nurse_df = pd.DataFrame(level_nurse_rows).set_index("Triage level")

print(f"\nMean required nurses/hour by triage level, across assumed review durations:")
print(level_nurse_df.to_string())

# --- Feasibility assessment (follow-up, 2 Aug 2026 meeting): is meeting the
# EMEWS review-frequency guideline actually achievable with current/predicted
# staffing? Alison specifically suggested 10 min/review as a working
# assumption in that meeting (already covered by the sensitivity range above,
# not a new column) - so the 10-min row below is the one to read first, with
# the other three durations kept alongside it for the same reason the
# sensitivity sweep exists: no single assumed duration is presented as fact.
# "Infeasible" here means the assumption-implied nurse requirement for that
# hour exceeds avg_concurrent (ALL on-duty ED staff, not nursing-only - see
# the caveat above), i.e. even if every staff member on duty were a reviewing
# nurse, the guideline's review frequency could not be met that hour.
def summarise_feasibility(sub, label):
    row = {"Segment": label, "n_hours": len(sub)}
    for m in SENSITIVITY_MINUTES_PER_REVIEW:
        req_col = f"required_nurses_{m}min_total"
        shortfall = (sub[req_col] - sub["avg_concurrent"]).clip(lower=0)
        infeasible = sub[req_col] > sub["avg_concurrent"]
        row[f"% hours infeasible @ {m}min"] = round(100 * infeasible.mean(), 1)
        row[f"Mean shortfall @ {m}min"] = round(shortfall.mean(), 2)
    return row

feasibility_rows = [
    summarise_feasibility(df, f"Full {test_year} test year"),
    summarise_feasibility(df[df["is_real_staffing"]], "Real rota staffing (Jul-Dec 2024)"),
    summarise_feasibility(df[~df["is_real_staffing"]], "Backfilled staffing (Jan-Jun 2024)"),
]
feasibility_df = pd.DataFrame(feasibility_rows).set_index("Segment")

print(f"\n{'='*70}")
print("FEASIBILITY: can current/predicted staffing meet the EMEWS guideline?")
print("(10 min/review = Alison's suggested assumption, 2 Aug 2026 meeting)")
print(f"{'='*70}")
print(feasibility_df.to_string())

save_table_as_image(feasibility_df, plot_dir, "feasibility_summary_table.png",
                     title=f"Feasibility of Meeting EMEWS Guideline vs Current Staffing ({test_year} Test Year)")

# --- Breakdown by hour-of-day (does the gap widen overnight?) ---
agg_kwargs = {
    "mean_required": ("total_required_reviews", "mean"),
    "mean_required_actual": ("total_required_reviews_actual", "mean"),
    "mean_staff": ("avg_concurrent", "mean"),
}
for m in SENSITIVITY_MINUTES_PER_REVIEW:
    agg_kwargs[f"mean_nurses_{m}min"] = (f"required_nurses_{m}min_total", "mean")
by_hour = df.groupby("hour_of_day").agg(**agg_kwargs).reset_index()

# Plot 1: required reviews (predicted-driven) vs actual staff, by hour of day,
# with the actual-census-based figure overlaid as a dashed line for validation
fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.bar(by_hour["hour_of_day"], by_hour["mean_required"], color="#c0392b", alpha=0.7, label="Mean required reviews/hour (predicted census x EMEWS)")
ax1.plot(by_hour["hour_of_day"], by_hour["mean_required_actual"], color="#7f0000", linestyle="--", marker="d", linewidth=1.5, label="Mean required reviews/hour (actual census x EMEWS)")
ax1.set_xlabel("Hour of day")
ax1.set_ylabel("Required post-triage reviews/hour", color="#c0392b")
ax1.tick_params(axis="y", labelcolor="#c0392b")
ax2 = ax1.twinx()
ax2.plot(by_hour["hour_of_day"], by_hour["mean_staff"], color="#4a6fa5", marker="o", linewidth=2, label="Mean actual staff on duty")
ax2.set_ylabel("Actual staff on duty (avg_concurrent)", color="#4a6fa5")
ax2.tick_params(axis="y", labelcolor="#4a6fa5")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
plt.title(f"Required Nursing Reviews (Model-Predicted Census) vs Actual Staffing by Hour of Day ({test_year} test year)")
fig.tight_layout()
save_plot(plot_dir, "required_reviews_vs_staff_by_hour.png")

# Plot 2: required reviews by triage level (bar)
plt.figure(figsize=(7, 5))
levels = list(level_means.keys())
values = list(level_means.values())
plt.bar(levels, values, color=["#e67e22", "#c0392b", "#8e44ad"])
plt.xlabel("Triage level")
plt.ylabel("Mean required reviews/hour")
plt.title(f"Mean Required Post-Triage Reviews/Hour by Triage Level ({test_year} test year)")
for i, v in enumerate(values):
    plt.text(i, v, f"{v:.1f}", ha="center", va="bottom")
plt.tight_layout()
save_plot(plot_dir, "required_reviews_by_triage_level.png")

# Plot 3: distribution of reviews_per_staff ratio, real vs backfilled staffing
plt.figure(figsize=(9, 5))
plt.hist(df.loc[df["is_real_staffing"], "reviews_per_staff"].dropna(), bins=40, alpha=0.6,
         label="Real rota staffing (Jul-Dec 2024)", color="#4a6fa5")
plt.hist(df.loc[~df["is_real_staffing"], "reviews_per_staff"].dropna(), bins=40, alpha=0.6,
         label="Backfilled staffing (Jan-Jun 2024)", color="#e67e22")
plt.xlabel("Required reviews per staff member on duty")
plt.ylabel("Hours")
plt.title(f"Distribution of Reviews-per-Staff Ratio ({test_year} test year)")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "reviews_per_staff_distribution.png")

# Plot 4: required nurses by hour of day, across assumed durations, vs actual staff
plt.figure(figsize=(12, 6))
colors = ["#f1c40f", "#e67e22", "#c0392b", "#7f0000"]
for m, c in zip(SENSITIVITY_MINUTES_PER_REVIEW, colors):
    plt.plot(by_hour["hour_of_day"], by_hour[f"mean_nurses_{m}min"], marker="o",
              color=c, label=f"Required nurses (assumed {m} min/review)")
plt.plot(by_hour["hour_of_day"], by_hour["mean_staff"], marker="s", linewidth=2.5,
          color="#2c3e50", linestyle="--", label="Actual staff on duty (avg_concurrent)")
plt.xlabel("Hour of day")
plt.ylabel("Nurses")
plt.title(f"Required Nurses (Sensitivity by Assumed Review Duration) vs Actual Staffing ({test_year})")
plt.legend(fontsize=8)
plt.tight_layout()
save_plot(plot_dir, "required_nurses_sensitivity_by_hour.png")

# Plot 5: required nurses by triage level, grouped by assumed duration
plt.figure(figsize=(9, 6))
levels = list(REVIEWS_PER_HOUR.keys())
x = np.arange(len(levels))
width = 0.2
for i, m in enumerate(SENSITIVITY_MINUTES_PER_REVIEW):
    vals = [level_nurse_df.loc[lvl, f"Required nurses @ {m}min/review"] for lvl in levels]
    bars = plt.bar(x + (i - 1.5) * width, vals, width, label=f"{m} min/review", color=colors[i])
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
plt.xticks(x, [f"Triage {lvl}" for lvl in levels])
plt.xlabel("Triage level")
plt.ylabel("Mean required nurses/hour")
plt.title(f"Required Nurses by Triage Level, Sensitivity by Assumed Review Duration ({test_year})")
plt.legend(title="Assumed duration")
plt.tight_layout()
save_plot(plot_dir, "required_nurses_by_triage_level_sensitivity.png")

# Plot 6: validation - predicted-based vs actual-based required reviews/hour (scatter, y=x reference)
plt.figure(figsize=(7, 7))
plt.scatter(df["total_required_reviews_actual"], df["total_required_reviews"], s=4, alpha=0.15, color="#4a6fa5")
lims = [0, max(df["total_required_reviews_actual"].max(), df["total_required_reviews"].max()) * 1.05]
plt.plot(lims, lims, color="#c0392b", linestyle="--", linewidth=1.5, label="y = x")
plt.xlabel("Required reviews/hour (actual census x EMEWS)")
plt.ylabel("Required reviews/hour (predicted census x EMEWS)")
plt.title(f"Validation: Predicted- vs Actual-Based Required Reviews ({test_year})\nMAE {req_mae:.1f}/hr, r = {req_corr:.3f}")
plt.legend()
plt.tight_layout()
save_plot(plot_dir, "required_reviews_validation_predicted_vs_actual.png")

# Summary table as an image (thesis-ready)
save_table_as_image(summary_df, plot_dir, "staffing_gap_summary_table.png",
                     title=f"Staffing Gap Summary ({test_year} Test Year)")
save_table_as_image(nurse_summary_df, plot_dir, "nurse_fte_sensitivity_summary_table.png",
                     title=f"Nurse-FTE Sensitivity Summary ({test_year} Test Year) - Assumption-Based")
save_table_as_image(level_nurse_df, plot_dir, "nurse_fte_by_triage_level_table.png",
                     title=f"Required Nurses by Triage Level, Sensitivity ({test_year} Test Year)")

# --- Save outputs ---
out_cols = ["avg_concurrent", "is_real_staffing", "total_required_reviews", "total_required_reviews_actual", "reviews_per_staff"] + \
           [f"predicted_triage_{lvl}" for lvl in REVIEWS_PER_HOUR] + \
           [f"actual_triage_{lvl}" for lvl in REVIEWS_PER_HOUR] + \
           required_cols_out + actual_required_cols_out + \
           nurse_total_cols + [c for cols in nurse_level_cols.values() for c in cols]
hourly_out_path = os.path.join(models_dir, f"staffing_gap_hourly_{test_year}.csv")
df[out_cols].to_csv(hourly_out_path)
print(f"\nSaved: {hourly_out_path}")

summary_path = os.path.join(models_dir, f"staffing_gap_summary_{test_year}.csv")
summary_df.to_csv(summary_path)
print(f"Saved: {summary_path}")

nurse_summary_path = os.path.join(models_dir, f"nurse_fte_sensitivity_summary_{test_year}.csv")
nurse_summary_df.to_csv(nurse_summary_path)
print(f"Saved: {nurse_summary_path}")

feasibility_path = os.path.join(models_dir, f"feasibility_summary_{test_year}.csv")
feasibility_df.to_csv(feasibility_path)
print(f"Saved: {feasibility_path}")

level_nurse_path = os.path.join(models_dir, f"nurse_fte_by_triage_level_{test_year}.csv")
level_nurse_df.to_csv(level_nurse_path)
print(f"Saved: {level_nurse_path}")

by_hour_path = os.path.join(models_dir, f"staffing_gap_by_hour_{test_year}.csv")
by_hour.to_csv(by_hour_path, index=False)
print(f"Saved: {by_hour_path}")

meta_path = os.path.join(models_dir, f"staffing_gap_meta_{test_year}.json")
with open(meta_path, "w") as f:
    json.dump({
        "source_guideline": "EMEWS - NCEC National Clinical Guideline No. 18, Department of Health (Ireland), October 2018, Section 2.9.1 / Figure 2",
        "census_data_source": (
            "PREDICTED (1-hour-ahead, out-of-sample) per-triage-level census from "
            "model/triage_occupancy/xgboost_model.py's saved predictions "
            "(data/models/triage_occupancy/triage_occupancy_predictions_2024_xgboost_triage*.csv), "
            "NOT the raw historical census - this makes the required-reviews/required-nurses figures "
            "genuinely forward-looking staffing-planning outputs rather than a backward-facing audit."
        ),
        "reviews_per_hour_by_triage_level": REVIEWS_PER_HOUR,
        "triage_1_and_5_excluded": "Triage 1 (1:1 resuscitation care) and Triage 5 (no routine review) excluded per guideline",
        "test_year": test_year,
        "real_staffing_start": str(real_staffing_start.date()),
        "n_hours_real_staffing": n_real,
        "n_hours_backfilled_staffing": len(df) - n_real,
        "prediction_vs_actual_validation": {
            "note": "Sanity check on how much using predicted (vs actual) census moves the required-reviews figure.",
            "mae_reviews_per_hour": round(req_mae, 3),
            "mae_pct_of_actual_mean": round(req_mae / req_actual_mean * 100, 2),
            "correlation": round(req_corr, 4),
            "per_level_test_r2_reference": {
                "2.0": 0.861, "3.0": 0.888, "4.0": 0.670,
            },
        },
        "summary": summary_df.reset_index().to_dict(orient="records"),
        "nurse_fte_sensitivity": {
            "method": "required_nurses = required_reviews_per_hour x (assumed_minutes_per_review / 60)",
            "assumed_minutes_per_review": SENSITIVITY_MINUTES_PER_REVIEW,
            "caveat": (
                "The EMEWS guideline (re-checked in full, 152 pages, 28 July 2026) does NOT state a "
                "minutes-per-review duration anywhere - Section 2.6.1 notes Phase 2 testing identified "
                "this figure but never discloses its value. These durations (5/10/15/20 min) are "
                "assumptions chosen to bound a plausible range, NOT derived from the guideline or fitted "
                "from data. Validate against a real nursing-workload source (e.g. Alison, or a published "
                "time-motion study) before citing a specific figure in the thesis."
            ),
            "summary_by_segment": nurse_summary_df.reset_index().to_dict(orient="records"),
            "summary_by_triage_level": level_nurse_df.reset_index().to_dict(orient="records"),
        },
        "feasibility_assessment": {
            "note": (
                "Follow-up from the 2 Aug 2026 supervisor meeting: is meeting the EMEWS guideline's "
                "review frequency achievable with current/predicted staffing? Alison suggested 10 "
                "min/review as a working assumption in that meeting - the '@ 10min' columns below are "
                "the ones to read first, kept alongside the other 3 assumed durations for the same "
                "reason the sensitivity sweep exists (no single duration is asserted as fact). "
                "'% hours infeasible' = share of hours where the assumption-implied nurse requirement "
                "exceeds avg_concurrent (ALL on-duty ED staff, not nursing-only)."
            ),
            "assumed_triage_category_constant_per_stay": (
                "Per the 2 Aug 2026 meeting: since the raw data only records each patient's initial "
                "triage assessment (no subsequent-update field), this analysis - like "
                "model/triage_occupancy/xgboost_model.py upstream - assumes a patient's triage category "
                "is fixed for the whole stay. This is a data-limitation assumption, not a clinical claim."
            ),
            "summary_by_segment": feasibility_df.reset_index().to_dict(orient="records"),
        },
    }, f, indent=2)
print(f"Saved: {meta_path}")

print("\nStaffing gap calculation complete.")
