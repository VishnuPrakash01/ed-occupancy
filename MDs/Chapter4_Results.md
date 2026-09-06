# Chapter 4 — Results

This chapter presents the results of the pipeline described in Chapter 3, following the same structure. The analysis covers exploratory data analysis of the raw, generated, and merged datasets; evaluation of secondary TTC/TTT models; assessment of the context-only baseline and the primary lagged or rolling occupancy model; comparison of Lasso sparse models; analysis of three robustness splits; a hyperparameter sweep and Rashomon-set analysis; triage-stratified concurrent census; and the EMEWS staffing gap analysis. All figures are from a single, complete pipeline run with 32 steps. The PRIMARY split is trained on 2014–2022, validated on 2023, and tested on 2024 unless otherwise noted.

## 4.1 Exploratory Data Analysis: Characterising the Raw, Generated, and Merged Datasets

Before model training, the three core datasets—the raw patient-level attendances, the real and backfilled staffing series, and the merged hourly dataset described in Chapter 3—are directly characterised. All figures below are based on the same pipeline run as the rest of this chapter, using the raw patient dataset (777,176 rows), the real rota extract (182 days), the backfilled staffing series (4,018 days), and the processed merged/hourly outputs from preprocessing and feature engineering.

**Raw patient-level attendance data.** The 777,176 attendance records span 1 January 2014 to 31 December 2024, increasing from 58,267 attendances in 2014 to 86,752 in 2024—a 48.9% rise, closely matching the 87,194 UHL presentations reported by HIQA for 2024 (Chapter 1). This alignment indicates that the synthetic dataset accurately reflects real attendance volumes. Both `TTC_minutes` and `TTT_minutes` are heavily right-skewed (mean 147.5 vs median 82.1 minutes for TTC; mean 17.9 vs median 6.0 minutes for TTT), which is why both are log-transformed in Section 3.1.4 before modelling. `HoursinEd` contains extreme outliers (maximum 88,588 hours, median 5.3), with 7.79% of rows exceeding the 48-hour cap applied during feature engineering (Section 3.2). These are considered synthetic-data artefacts rather than genuine extreme stays. The table below summarises these and the remaining fields.

| Field | Summary |
|---|---|
| Rows / date range | 777,176 records, 2014-01-01 -- 2024-12-31 |
| Age | mean 39.4, median 38, range 0--110 |
| Admitted | 22.47% |
| Over6Hours / Over9Hours | 45.35% / 31.33% |
| Over24 / Over75 (trolley waits) | 13.57% / 11.31% |
| TTC_minutes | mean 147.5, median 82.1, std 177.4, max 17,880 |
| TTT_minutes | mean 17.9, median 6.0, std 127.0, max 80,828 |
| HoursinEd | median 5.3h; 7.79% exceed the 48h cap |

![Annual attendance counts, 2014-2024, raw patient-level dataset.](../plots/eda/new_raw_patient_data/00_patients_per_year.png)

`TriageCategory` (the field bucketed into `UNKNOWN` pre-2017, Chapter 3) splits as shown in the figure below: triage 3 = 54.13%, triage 2 = 16.52%, triage 4 = 5.96%, triage 5 = 0.40%, triage 1 = 0.19%, and missing/`UNKNOWN` = 22.82% — the last figure confirming the pre-2017 electronic-capture gap described in Chapter 3 rather than random missingness (missingness by year is 100% for 2014--2015, 91.8% for 2016, then effectively 0% from 2017 onward). Missingness is otherwise concentrated in `EdLocationName_token` (43.68%), `PresentingComplaint_base` (26.24%), and `EdLocationName_base` (22.76%); `TTC_minutes` is missing for only 0.01% of rows. The three most common presenting complaints are UNWELL ADULT (139,716), INJURY (86,002), and ABDOMINAL PAIN (50,921) — the full top-15 breakdown is given in the second figure below; the three busiest ED zones are ZONE A (218,783 records), PAEDS (117,998), and TRIAGE (57,167).

![TriageCategory distribution, raw patient-level dataset (including the pre-2017 UNKNOWN bucket).](../plots/eda/new_raw_patient_data/11_triage_category_distribution.png)

![Top 15 presenting complaints, raw patient-level dataset.](../plots/eda/new_raw_patient_data/07_presenting_complaints.png)

**Patient attendances by year.** Annual attendance counts (see figure above) rise from 58,267 in 2014 to 86,752 in 2024, with a visible dip to 65,663 in 2020 coinciding with the COVID-19 pandemic, before recovering to 73,741 in 2021 and climbing steadily through 2022–2024 (79,124, 79,538, 86,752). This year-on-year trend underlies the 48.9% growth figure reported above, and the 2020 dip is consistent with the reduced ED attendances widely reported across Irish hospitals during the initial pandemic period rather than a data artefact.

**Backfilled staffing series.** The figure below shows the resulting annual mean `unique_staff_working` across 2014–2024, rising smoothly toward the observed 2024 real-rota baseline by construction of the backward compounding-decay procedure (Chapter 3).

![Backfilled staffing series: annual mean unique_staff_working, 2014-2024, showing the 1.6%-per-year compounding growth applied backward from the 2024 real-rota baseline.](../plots/eda/backfilled_staffing/02_decay_trend_by_year.png)

**Merge diagnostics.** The two merge-quality checks described in Chapter 3 are reproduced in this run: the direct (first-attempt) merge leaves 94.46% of patient rows without real staffing data (only 43,047 of 777,176 rows, 5.54%, fall within the real rota window), and the backfill-validation check on the 177-day real/backfilled overlap yields a 67.8% exact match rate on `avg_concurrent` (mean absolute difference 0.115, median 0.0; see figure below). Both results match the figures reported in Chapter 3, confirming that this EDA and the modelling pipeline use the same underlying data. The `time_bin_mismatch` flag (Section 3.1.4) is 0.0% for this dataset version, indicating that the raw `time_bin` label and the hour-derived `expected_time_bin` agree for every row in the current student-supplied dataset.

![Backfill-validation overlay: real vs backfilled avg_concurrent over the 177-day real/backfilled overlap window.](../plots/eda/backfilled_staffing/03_backfill_validation_overlay.png)

**Merged hourly occupancy dataset.** The reconstructed hourly series (Section 3.2) contains 96,473 rows, with a mean occupancy (`patients_present`) of 84.8 (median 75, range 0–220), or 148.8% of the 57-bed capacity (median 131.6%, max 386.0%; distributions shown in the first figure below). This confirms the chronic overcrowding documented from HIQA data in Chapter 1. Mean concurrent census is highest for triage 3 (35.7) and triage 2 (13.5), and lowest for triage 1 (0.14) and triage 5 (0.26), which later determines forecast difficulty by level (Section 4.8). `patients_present` correlates weakly with `avg_concurrent` (r = 0.008) and `admission_load_ratio` (r = 0.161), while the latter two correlate more strongly with each other (r = 0.369; full correlation matrix in the second figure below). Occupancy and same-hour staffing are essentially uncorrelated, consistent with staffing being rostered in advance rather than reactively, and with the baseline model (Section 4.3) weighting `avg_concurrent` lightly relative to arrival and admission-load features.

![Distribution of hourly patients_present and occupancy_rate_pct, merged hourly dataset.](../plots/eda/occupancy/01_occupancy_distributions.png)

![Correlation matrix of hourly features, merged hourly dataset.](../plots/eda/occupancy/11_correlation_matrix.png)

One data-quality limitation should be noted: mean annual occupancy is significantly higher in 2015 (149.0) and 2016 (157.7) than in surrounding years (2014: 53.2; 2017: 61.3; 2018–2024 range 47.9–92.1). Because `TriageCategory` is entirely missing for 2014–2015 and 91.8% missing for 2016, this period also has the largest `UNKNOWN`-triage bucket. The elevated occupancy figures likely reflect an artifact of the synthetic data generation process for these early years, rather than a genuine historical spike. This point is consistent with the pre-2017 data-availability limitation noted in Chapter 3 and does not affect the PRIMARY split's 2023/2024 validation and test years.

*For a more comprehensive set of exploratory plots across all pipeline stages, refer to the accompanying interactive dashboard (`dashboard/app.py`), deployed at <https://ed-occupancy.streamlit.app/>, which allows users to browse each EDA script's plots on demand.*

## 4.2 Secondary Models: TTC/TTT Prediction

XGBoost and Random Forest were each trained on four targets — `TTC_minutes`, `TTT_minutes`, and their log-transformed counterparts — using the conventional random 80/20 split described in Section 3.3.1. Results are given in the table below.

| Target | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| TTC_minutes | XGBoost | 99.07 | 149.65 | 0.3036 |
| TTC_minutes | Random Forest | 101.75 | 153.57 | 0.2667 |
| TTT_minutes | XGBoost | 15.49 | 230.86 | 0.0050 |
| TTT_minutes | Random Forest | 15.69 | 231.26 | 0.0015 |
| log_TTC_minutes | XGBoost | 1.08 | 1.42 | 0.2335 |
| log_TTC_minutes | Random Forest | 1.10 | 1.44 | 0.2123 |
| log_TTT_minutes | XGBoost | 0.85 | 1.06 | 0.3206 |
| log_TTT_minutes | Random Forest | 0.86 | 1.06 | 0.3148 |

Both models explain a meaningful share of TTC variance (R² 0.21–0.30) but almost none of TTT variance (R² ≤ 0.005), an asymmetry that repeats across both raw and log-transformed targets and both model families. `TriageCategory` is consistently the single most important feature for every TTC target (XGBoost importance 0.194 on the raw scale, 0.421 log-transformed) and dominates log_TTT_minutes even more strongly (0.822), yet TTT itself remains almost entirely unexplained by any feature set tested regardless of the log transform. This is consistent with TTT being driven by operational factors not captured in the current feature set — the record contains no queue-position or concurrent-staffing-at-triage variable, which is precisely the gap the occupancy-based approach in the rest of this thesis is designed to address instead of relying on patient-level features alone.

For TTC, `Over6Hours` and `Over9Hours` (themselves downstream indicators of delay) and contextual features (`hour`, `EdLocationName_base`, `time_bin`) rank alongside `TriageCategory`, while staffing features (`avg_concurrent`, `avg_unique_staff`, `staff_hours`) appear only as minor contributors (combined importance under 0.11 in every XGBoost run). Random Forest's feature ranking differs somewhat from XGBoost's — `EdLocationName_base` and `hour` outrank `TriageCategory` for raw TTC under Random Forest — but the same broad pattern holds across both model families: location and time-of-day context matter about as much as triage acuity itself for predicting how long a patient waits to see a clinician.

## 4.3 Baseline Model: Occupancy Forecasting from Context Alone

Trained on the 16-feature context-only set (Section 3.3.2), on the PRIMARY time-based split (train 2014–2022, validate 2023, test 2024; table below):

| Model | Split | MAE | RMSE | R² |
|---|---|---|---|---|
| XGBoost | Train | 15.89 | 21.05 | 0.7662 |
| XGBoost | Val | 11.67 | 14.62 | 0.4350 |
| XGBoost | Test | 12.19 | 15.33 | 0.4918 |
| Random Forest | Train | 8.02 | 10.87 | 0.9376 |
| Random Forest | Val | 14.54 | 18.16 | 0.1285 |
| Random Forest | Test | 12.33 | 15.32 | 0.4923 |
| Lasso (α=0.0003) | Train | 26.69 | 34.56 | 0.3698 |
| Lasso (α=0.0003) | Val | 15.18 | 18.86 | 0.0606 |
| Lasso (α=0.0003) | Test | 16.56 | 20.35 | 0.1043 |

Context alone explains roughly half of test-set occupancy variance for the two tree ensembles (Test R² ≈ 0.49 for both XGBoost and Random Forest, essentially tied) but substantially less for Lasso (Test R² 0.1043) — a first indication that a meaningful share of what the tree models extract from calendar/arrivals/staffing context is nonlinear structure a linear model cannot capture, not simply a matter of feature availability. The Lasso alpha sweep selected the least-regularised value tested (α=0.0003), and all 16 features remain nonzero at that alpha, meaning this feature set is not sparse in any meaningful sense even at the accuracy-maximising setting.

For both tree ensembles, arrival counts by triage level dominate feature importance — `arrivals_triage_UNKNOWN` and `arrivals_triage_3.0` together account for roughly 60% of XGBoost's importance, and `admission_load_ratio` and `arrivals_triage_UNKNOWN` together account for roughly two-thirds of Random Forest's — with staffing (`avg_concurrent`) and calendar features (`hour_of_day`, `month`, `week_of_year`, `day_name`, `season`) contributing comparatively little on their own. This establishes the baseline this thesis extends in Section 4.4: demand signals visible at the moment of forecast (arrivals, admission pressure) already carry substantial predictive value, even before the model is given any information about the target's own recent history.

## 4.4 Primary Model: Adding Lagged and Rolling Occupancy History

Extending the baseline with nine lag/rolling features (25 features total, Section 3.3.3), same PRIMARY split (table below):

| Model | Split | MAE | RMSE | R² |
|---|---|---|---|---|
| XGBoost | Train | 4.37 | 5.60 | 0.9835 |
| XGBoost | Val | 4.71 | 6.00 | 0.9050 |
| XGBoost | Test | 4.98 | 6.34 | 0.9131 |
| Random Forest | Train | 3.54 | 4.55 | 0.9891 |
| Random Forest | Val | 4.68 | 5.99 | 0.9053 |
| Random Forest | Test | 4.94 | 6.28 | 0.9147 |
| Lasso (α=0.01) | Train | 4.65 | 5.93 | 0.9814 |
| Lasso (α=0.01) | Val | 4.90 | 6.19 | 0.8987 |
| Lasso (α=0.01) | Test | 5.20 | 6.56 | 0.9069 |

![XGBoost primary model: actual vs predicted (t+1h) hourly patients_present, first 30 days of the 2024 test set.](../plots/primary_models/occupancy/xgboost/actual_vs_predicted_30d.png)

The figure above shows the XGBoost primary model's actual-vs-predicted trace over the first 30 days of the test year. Adding recent-occupancy history produces a large jump in test-set accuracy for all three model families — Test R² rises from 0.4918→0.9131 (XGBoost, +0.4213), 0.4923→0.9147 (Random Forest, +0.4224), and 0.1043→0.9069 (Lasso, +0.8026, full results in Section 4.5) — confirming that recent occupancy history, not context alone, is the dominant source of predictive signal for this task, consistent with the ablation logic set out in Section 3.3.3. Lasso's jump is the largest of the three in absolute R² terms, precisely because its baseline (context-only) starting point was so much weaker (Section 4.3); its test-set accuracy still trails both tree ensembles once lag/rolling features are added. XGBoost's feature importance is concentrated almost entirely in `lag_2h` (0.504) and `lag_1h` (0.322), which together account for over 82% of total importance; `roll_mean_24h`, `roll_mean_4h`, and `lag_168h` contribute a further 12% combined, and every context feature from the baseline (arrivals, staffing, admission load, calendar) drops to a combined importance under 3%. Random Forest concentrates even more heavily on a single feature, `lag_1h` (0.970), with every other feature — including all other lag/rolling terms — contributing under 2% each.

This importance concentration is itself informative: once the model is given the most recent one or two hours of occupancy, essentially all of the remaining features (including the triage-level arrival counts and admission-load ratio that dominated the baseline) become close to redundant for a one-hour-ahead forecast. Section 4.6 examines whether this pattern — and the accuracy it produces — holds up outside the comparatively stable PRIMARY split.

## 4.5 Sparse-Model Comparison: Lasso Regression

On the same 25-feature PRIMARY split (Section 3.3.4), the alpha sweep selected α=0.01 (best validation R²; table below):

| Split | MAE | RMSE | R² |
|---|---|---|---|
| Train | 4.65 | 5.93 | 0.9814 |
| Val | 4.90 | 6.19 | 0.8987 |
| Test | 5.20 | 6.56 | 0.9069 |

Sparsity: 23 of 25 features retain nonzero coefficients at the selected alpha (92%) — essentially the full feature set. Lasso's test-set accuracy (R² 0.9069) sits close to, but measurably below, both tree ensembles (XGBoost 0.9131, Random Forest 0.9147): a gap of roughly 0.006–0.008 R², small enough that a linear model captures nearly all of the same predictive signal, but real enough that some of it is genuinely nonlinear.

The largest standardised coefficients (figure below) are `lag_1h` (39.39), `roll_mean_24h` (13.65), `lag_4h` (−4.78), `arrivals` (3.44), `lag_8h` (−2.72), `lag_24h` (−2.27), and `lag_168h` (2.25) — the same lag/rolling features that dominate the tree ensembles' importance rankings also dominate Lasso's coefficients, a reassuring cross-model agreement on which features actually matter. `lag_168h` (same hour, one week earlier) ranks seventh by coefficient magnitude despite `week_of_year` being available to the model as a direct seasonality feature, addressing the question raised in Section 3.3.3's calendar-features discussion directly: if `lag_168h`'s importance were merely proxying for annual seasonality, adding `week_of_year` should have suppressed it, and it did not — `lag_168h` retains a real, if modest, contribution consistent with a genuine weekly demand cycle rather than a seasonality artefact.

![Lasso standardised coefficients (alpha=0.01), 23/25 nonzero, t+1h occupancy prediction.](../plots/primary_models/lasso/coefficients.png)

Comparing this against the context-only Lasso from Section 4.3 (Test R² 0.1043) shows that losing lag/rolling history costs Lasso roughly 0.80 R² (0.9069→0.1043) — a far larger penalty than either tree ensemble pays for the same feature restriction (≈0.42 R², Section 4.3 vs 4.4), suggesting that a meaningful share of what the tree models extract from context alone (Section 4.3) is nonlinear interaction structure that a linear model cannot recover, independent of whether recent occupancy history is available.

**Feature-selection variant.** Restricting the model to only the features whose mean importance across the Rashomon set (Section 4.7) exceeds a fixed threshold — applied uniformly to every feature, including lag/rolling ones, per Section 3.3.4 — selected 7 of the 25 features at θ=0.01: Test R² = 0.8964, MAE = 5.566, RMSE = 6.919 (table below), a modest drop from the full 25-feature Lasso (R² 0.9069, MAE 5.196). The 7 retained features are `lag_1h`, `lag_2h`, `lag_24h`, `lag_168h`, `roll_mean_4h`, `roll_mean_24h`, and `arrivals`, of which 6 keep a nonzero coefficient at the selected alpha (α=0.03). Two individual lag features, `lag_4h` and `lag_8h`, and one rolling feature, `roll_std_24h`, all fail to individually clear the threshold despite belonging to the lag/rolling category that dominates accuracy overall (Section 4.4) — while `lag_24h` and `lag_168h` do survive. This supports the reading set out in Section 3.3.4: a lag feature can be redundant with the rest of the retained history (an adjacent lag or a rolling mean covering the same window) without the lag/roll category as a whole being uninformative. Only one of the sixteen non-lag/roll features, `arrivals`, survives at this threshold — reinforcing Section 4.4's finding that once recent occupancy history is available, most contextual features become close to redundant for a one-hour-ahead forecast.

| Model | Features | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Full Lasso (α=0.01) | 25 | 5.196 | 6.560 | 0.9069 |
| Feature-selection variant (α=0.03) | 7 (6 nonzero) | 5.566 | 6.919 | 0.8964 |

## 4.6 Robustness Across Time Regimes

**COVID-19 split** (train 2014–2018, validate 2019, test 2020) — no-lag baseline (table below):

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| XGBoost | 36.88 | 44.07 | −3.3094 |
| Random Forest | 23.44 | 32.45 | −1.3368 |

With lag/rolling history added (same architecture as Section 4.4; table below):

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| XGBoost | 4.90 | 6.31 | 0.9118 |
| Random Forest | 4.94 | 6.33 | 0.9110 |

**Post-COVID recovery split** (same train/validate window, test 2022–2024) — no-lag baseline (table below):

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| XGBoost | 17.72 | 22.18 | −0.1078 |
| Random Forest | 17.92 | 21.97 | −0.0876 |

With lag/rolling history added (table below):

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| XGBoost | 4.93 | 6.27 | 0.9115 |
| Random Forest | 5.10 | 6.52 | 0.9043 |

The no-lag baseline collapses under genuine structural change: both model families score *negative* Test R² on the COVID-19 onset year (worse than predicting the mean), and remain negative, though less severely, on the post-COVID recovery period. The full model with lag/rolling history recovers almost completely on both splits (Test R² 0.90–0.91, comparable to the PRIMARY split's 0.91–0.91), showing that recent occupancy history — not context alone — is what keeps the model usable across a structural break, not merely a marginal improvement confined to stable periods. Expressed as the R² gap between the full and baseline models on the same split (table below):

| Split | Model | R² (baseline) | R² (full) | Gap |
|---|---|---|---|---|
| PRIMARY (2024) | XGBoost | 0.4918 | 0.9131 | +0.4213 |
| PRIMARY (2024) | Random Forest | 0.4923 | 0.9147 | +0.4224 |
| COVID-19 (2020) | XGBoost | −3.3094 | 0.9118 | +4.2212 |
| COVID-19 (2020) | Random Forest | −1.3368 | 0.9110 | +2.2478 |
| post-COVID (2022–24) | XGBoost | −0.1078 | 0.9115 | +1.0193 |
| post-COVID (2022–24) | Random Forest | −0.0876 | 0.9043 | +0.9919 |

The gap is largest precisely where the baseline is weakest (COVID-19 onset, +2.25 to +4.22 R²) and smallest on the comparatively stable PRIMARY split (+0.42 R²) — lagged/rolling occupancy history is not just helpful under normal conditions, it is what makes the model viable at all under a genuine regime shift.

**Training-window comparison** (2017–2022 vs the 2014-start PRIMARY window, both tested on 2024; table below):

| Training window | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| 2014–2022 (PRIMARY) | 4.98 | 6.34 | 0.9131 |
| 2017–2022 | 4.96 | 6.31 | 0.9138 |

The two training windows produce essentially identical test-set accuracy (a difference of +0.0007 R² in favour of the shorter window) — starting training in 2017, when `TriageCategory` is directly observed rather than backfilled as `UNKNOWN`, costs nothing in accuracy relative to using the full 2014-start window. This resolves the discrepancy noted in Section 3.3.5: there is no evidence that the pre-2017 `UNKNOWN`-triage period harms the model, so the longer, 2014-start training window is retained as the PRIMARY configuration without loss of accuracy.

## 4.7 Hyperparameter Sweep and Rashomon-Set Analysis

**PRIMARY split.** Across the 16 `max_depth` × `n_estimators` combinations (Section 3.4), the best-performing configuration was `max_depth=5, n_estimators=300` (Test R²=0.9169, MAE=4.90, RMSE=6.20; Train R²=0.9859, a train–test gap of 0.069). Applying the ε=0.01 Rashomon tolerance around this best Test R², 15 of the 16 combinations qualify as a Rashomon set — every combination except the shallowest, smallest configuration (`max_depth=3, n_estimators=100`, Test R²=0.9024).

Within this 15-model Rashomon set, the single top-ranked feature is `lag_1h` for 11 models and `lag_2h` for the remaining 4 — a genuine but narrow disagreement confined to two adjacent, near-redundant lag terms, not a wholesale reordering of which features matter. Pairwise Spearman rank correlation of feature importances across the set is high (mean 0.973, min 0.910, max 0.998), and per-hour prediction disagreement is small relative to the scale of the target (mean range across the 15 models: 3.04 patients; median 2.64; 95th percentile 6.29; maximum 16.06 — against a mean test-set occupancy of roughly 85 patients and a maximum of 220). Pairwise Pearson correlation of the models' raw predictions is essentially 1 (mean 0.9978, min 0.9927).

**COVID-19 split.** The best configuration here is `max_depth=3, n_estimators=700` (Test R²=0.9210, MAE=4.66, RMSE=5.97; Train R²=0.9890, gap 0.068). The Rashomon set is tighter on this split — only 8 of 16 combinations qualify — again splitting between `lag_1h` and `lag_2h` as the top-ranked feature (2 distinct top-1 features across the set). Spearman correlation is slightly lower but still high (mean 0.954, min 0.895, max 0.996), and per-hour prediction disagreement is smaller in absolute terms than on the PRIMARY split (mean range 1.82 patients, median 1.63, 95th percentile 3.57, maximum 11.05), with near-identical Pearson correlation (mean 0.9988).

Taken together, both splits show a genuine but mild Rashomon effect: near-tied models agree closely on which features matter and produce closely correlated forecasts, with disagreement limited to a swap between two adjacent lag features rather than a broader reordering. This confirms predictive multiplicity is present in this dataset, consistent with the framework reviewed in Chapter 2 — though not the more dramatic "many good models disagree substantially" scenario that framework also allows for.

## 4.8 Triage-Stratified Concurrent Census

One XGBoost model per triage level, same PRIMARY split and architecture, own lag/rolling history per level (Section 3.5; table below):

| Triage level | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| 1 | 0.111 | 0.262 | 0.6823 |
| 2 | 2.568 | 3.287 | 0.8609 |
| 3 | 3.730 | 4.755 | 0.8875 |
| 4 | 0.737 | 0.955 | 0.6702 |
| 5 | 0.155 | 0.311 | 0.7562 |
| UNKNOWN | 0.004 | 0.007 | 0.0000 |

Triage levels 2 and 3 — the highest-volume acuity categories (mean concurrent census of 13.5 and 35.7 patients respectively, Section 4.1) — are forecast most accurately (Test R² 0.86 and 0.89). Levels 1, 4, and 5 are all comparatively rare (well under five patients present on average) and are forecast less accurately (Test R² 0.67–0.76), consistent with a low-variance, low-signal explanation rather than a modelling failure specific to those levels: `lag_1h`/`lag_2h` remain the dominant features for every level, mirroring the pooled occupancy model in Section 4.4. The `UNKNOWN` level's Test R² of exactly 0.0000 is an artefact of electronic triage capture beginning in 2017 (Section 3.1): by the 2024 test year the `UNKNOWN`-triage census is essentially always zero, leaving no variance for any model to explain (Test MAE 0.004 patients) — this is the expected outcome of the pre-2017 data-availability constraint, not evidence of a broken model.

## 4.9 Staffing-Gap Analysis: Comparison Against the EMEWS Guideline

**Validation of the predicted-census approach.** Comparing the total required-reviews-per-hour figure computed from the model's own one-hour-ahead predicted census (Section 3.6) against the same calculation using the actual historical census gives a mean absolute error of 16.38 reviews/hour — 7.2% of the actual-based mean of 227.17 reviews/hour — with a correlation of 0.944 between the two series. This is consistent with the per-level Test R² values in Section 4.8 (triage 2: 0.861, triage 3: 0.888, triage 4: 0.670) and confirms that driving the staffing-gap calculation from genuine forecasts, rather than known history, does not materially change the headline figures that follow.

**Required reviews.**

| Segment | Hours | Mean required reviews/hr | Max required reviews/hr |
|---|---|---|---|
| Full 2024 test year | 8,784 | 228.77 | 411.60 |

The mean and maximum required-reviews figures for the full test year are given in the table above. By triage level, mean required reviews/hour: triage 2 = 174.4, triage 3 = 53.1, triage 4 = 1.3 — triage 2's 10-minute review frequency dominates total required workload despite triage 3 carrying the larger raw concurrent census, since review frequency (set by the guideline) rather than census size is the primary driver here. Triage 1 and triage 5 are excluded from this calculation per the guideline (triage 1 receives 1:1 resuscitation care; triage 5 has no routine review requirement).

**Nurse-FTE sensitivity** (required nurses = required reviews/hour × assumed minutes-per-review ÷ 60, swept across two assumed durations — 5 and 10 minutes per review — since the EMEWS guideline \citep{doh2018} identifies that a review-duration figure was assessed during its own Phase 2 testing but never discloses its value; these two durations bound a plausible range rather than being derived from the guideline or fitted from data):

| Segment | @5 min | @10 min |
|---|---|---|
| Full 2024 test year | 19.06 | 38.13 |

The full-test-year sensitivity figures are given in the table above. By triage level (required nurses/hour): triage 2 = 14.54 (@5 min) / 29.07 (@10 min); triage 3 = 4.42 / 8.85; triage 4 = 0.10 / 0.21. No nursing-specific staffing figure exists anywhere in this project's data (Section 5.5), so these figures are reported as the guideline-implied nursing workload on its own terms, not compared against an actual-staffing baseline.

---
*Draft v1 — [date]. Written directly from a single complete pipeline run (32 steps, ~36.4 minutes) rather than recomputed; every figure above should be traceable to the corresponding saved model output described in Chapter 3. Section 4.1's EDA figures are the one exception to "taken from the pipeline log": they were computed directly from the same run's underlying raw, staffing, and processed merged/hourly data rather than the terminal output, since the EDA step's own console output wasn't part of the pasted log — the two cross-checks against Chapter 3's stated figures (94.46% direct-merge missingness, 67.8% backfill-validation match rate) both reproduced exactly, which is good evidence this is the same data the rest of the chapter describes. The Lasso feature-selection variant's numbers (Section 4.5, θ=0.01, 7/25 features) come from an earlier confirmed run rather than this specific pipeline run, since that step is not currently wired into the main pipeline run — worth re-running alongside the rest of the pipeline before final submission so every number in this chapter traces to the same run. As with Chapters 1–3, please sanity-check the interpretive claims (e.g. "nonlinear interaction structure," "genuine weekly demand cycle") against your own reading before treating them as final — the numbers themselves are taken directly from the logs, but the surrounding interpretation is my first pass, not yet reviewed by you or Alison.*

*Update (2026-08-11): the "Required reviews vs actual staffing" and "Nurse-FTE sensitivity" tables, and the "Feasibility" subsection, have been rewritten to match the current `staffing_gap.py` output (`data/models/staffing_gap/*.csv`, `staffing_gap_meta_2024.json`): the Real-rota/Backfilled segment split and the actual-staffing comparison columns no longer exist in the pipeline output (removed along with `avg_concurrent` on 2026-08-10, see `MDs/Project_Memory.md` Log 25), so both tables now report only the single "Full 2024 test year" segment, the sensitivity sweep is 5/10 minutes only, and the Feasibility subsection has been removed entirely rather than corrected, since no feasibility comparison is computed anywhere in the current pipeline.*
