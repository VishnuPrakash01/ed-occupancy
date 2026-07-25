# model/occupancy/staffing_need.py

## Purpose

Quantifies how much predicted occupancy actually changes in response to
staffing (`avg_concurrent`), using the already-trained occupancy XGBoost
model — a partial-dependence / elasticity analysis, not a new model.

## Input

- `data/processed/processed_hourly_occupancy.csv`.
- `data/models/occupancy_xgboost_model.joblib` +
  `occupancy_xgboost_model_meta.json` (produced by
  `model/occupancy/xgboost_model.py` — **must run first**).

## Output

- `plots/occupancy/staffing_need/`:
  `occupancy_vs_staffing_partial_dependence.png` (overall PDP curve, full
  0–10 staff sweep, historically-observed range shaded, 85% target and mean
  actual occupancy marked), `staffing_elasticity_distribution.png`
  (per-hour elasticity histogram over the observed range), and
  `occupancy_vs_staffing_by_regime.png` (PDP split by whether the hour was
  already over 100% capacity).
- `data/models/staffing_elasticity_2024.csv` — the averaged PDP curve
  (`avg_concurrent` → `mean_predicted_occupancy_pct`).

## What it does

1. Loads the persisted model and its exact training feature order.
2. Prints where `avg_concurrent` actually ranks in the model's
   `feature_importances_` (last real run: **rank 15 of 18**, importance
   0.0010 — near the bottom).
3. For every hour in the 2024 test set, holds all other features fixed and
   sweeps `avg_concurrent` across a grid (0.0 to 10.0, step 0.25) in one
   batched prediction call (hours × candidates rows, reshaped back to a
   grid) — 360,144 predictions (8,784 hours × 41 staffing levels) in one
   call rather than looping per hour.
4. Computes the overall partial-dependence curve (mean predicted occupancy
   at each staffing level, averaged across all hours), the change over the
   full tested range vs just the historically-observed range (3.00–4.67
   staff), and a per-hour elasticity (predicted occupancy at the low end of
   the observed range minus at the high end).
5. Splits the same partial-dependence curve by crowding regime (hours
   already over 100% capacity vs not).

## Key results (last real run)

`avg_concurrent` importance: 0.0010, rank 15 of 18. Mean actual occupancy in
2024: 146.1% of capacity, vs an 85% target — a 61.1 percentage-point gap.
Predicted occupancy barely moves across the full 0–10 staff range (147.1% →
147.1%, +0.0pp) or the observed range (147.0% → 147.0%, +0.02pp per +1
staff). Per-hour elasticity over the observed range: mean -0.03pp, std
0.14pp, range -0.66pp to +1.20pp — the effect is not just small on average,
it's small for almost every individual hour.

## Key decisions / caveats

- **This script replaced an earlier version** that searched for the minimum
  staffing keeping predicted occupancy ≤85%, framed as a pass/fail
  threshold. Against real data, that threshold was unreachable for **97.1%
  of hours even at 10 staff** (nearly 2.5× the actual historical maximum),
  because mean occupancy (146.1%) is already far above the 85% target and
  staffing has a genuinely weak marginal effect in the trained model. Rather
  than reporting a mostly-`NaN`/infeasible result, this version reports the
  effect size directly.
- **Confounding caveat (important):** staffing (`avg_concurrent`) for
  2014–2023 is backfilled from a day-of-week average with a fixed annual
  decay (`backfill_staff.py`), so it's almost deterministic given
  day-of-week/year rather than varying independently of demand. The model's
  weak sensitivity to `avg_concurrent` may partly reflect this lack of
  independent variation to learn from, rather than a definitively validated
  causal absence of a staffing effect. Only the real Jul 2024–Jan 2025 rota
  window has genuine independent staffing variation. Treat this script's
  output as a response-surface / what-if reading, not a causal estimate.
- Candidates outside 3.00–4.67 (the historically observed range) are
  extrapolation for a tree-based model — the full-range PDP curve is shown
  for context, but the observed-range shaded region is what should actually
  be trusted.
- Feature set is now 18 columns (down from 22 — `admitted_count`,
  `ed_only_patients`, `admission_rate`, `available_capacity` removed from
  `features.py`), hence rank 15 of 18 rather than the previous 18 of 22.

## Depends on

`model/occupancy/_data.py` (`load_hourly`, for consistent feature
engineering), `utils.py` (`save_plot`), `joblib`.
