"""
utils.py
Shared helpers used across eda/ and model/*/ scripts: consistent console
section headers, a single save_plot() so every script writes PNGs the same
way (300 dpi, tight bbox, auto-creates its output directory), the
train/val/test split + evaluation + lag/rolling-feature logic shared by
every model/*/_data.py module, and a couple of small preprocessing/
reporting utilities.

This is the single canonical copy - every script reaches it the same way,
regardless of folder depth: compute project_root from __file__, add it to
sys.path if not already there, then `from utils import ...`.

evaluate()/time_split()/add_lag_roll_features() used to be copy-pasted
identically into every model/{baseline,occupancy,covid19,post_covid19,
triage_occupancy}/_data.py (five near-byte-identical copies). Consolidated
here (2026-07-25 cleanup pass) so there's one definition to maintain; each
_data.py now does `from utils import evaluate, time_split,
add_lag_roll_features` and re-exports them, so every model script's
existing `from _data import load_hourly, time_split, evaluate` keeps
working unchanged - imported names become attributes of the importing
module, so _data.py transparently forwards them.
"""

from pathlib import Path

import matplotlib.pyplot as plt


def save_plot(directory, filename, dpi=300):
    """Save the current matplotlib figure to directory/filename and close it.
    `directory` may be a str or a Path; it's normalised to Path here so
    every caller gets consistent path handling regardless of which it
    passes in."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    filepath = directory / filename
    plt.savefig(filepath, dpi=dpi, bbox_inches="tight")
    print(f"  Saved: {filepath}")
    plt.close()


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def subsection(title):
    print(f"\n--- {title} ---")


def evaluate(name, y_true, y_pred):
    """Compute MAE/RMSE/R2, print a formatted block, and return them as a
    dict. `name` is just a label for the printed block and the returned
    "split" field (usually "Train"/"Val"/"Test", but e.g. lasso_model.py
    also uses tagged labels like "alpha=0.01 / Val")."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    print(f"\n{name} Performance:")
    print(f"  MAE  : {mae:.3f} patients")
    print(f"  RMSE : {rmse:.3f} patients")
    print(f"  R²   : {r2:.4f}")
    return {"split": name, "MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 4)}


def time_split(model_df, cols, train_years, val_years, test_years):
    """Time-based train/val/test split by the `year` column - identical
    logic across every model/*/_data.py module. The test-year range is
    printed as "min-max" when it spans multiple years (e.g. post_covid19's
    2022-2024) and as the literal year list otherwise (e.g. "[2024]")."""
    train = model_df[model_df["year"].isin(train_years)]
    val = model_df[model_df["year"].isin(val_years)]
    test = model_df[model_df["year"].isin(test_years)]

    test_label = (f"{min(test_years)}-{max(test_years)}"
                  if len(set(test_years)) > 1 else f"{list(test_years)}")

    print(f"\nTrain : {len(train):,} rows ({min(train_years)}-{max(train_years)})")
    print(f"Val   : {len(val):,} rows  ({list(val_years)})")
    print(f"Test  : {len(test):,} rows  ({test_label})")

    return (train[cols], train["target"],
            val[cols], val["target"],
            test[cols], test["target"])


def add_lag_roll_features(hourly, target_col, lag_hours=(1, 2, 4, 8, 24, 168), roll_windows=(4, 24)):
    """Add lag_<h>h / roll_mean_<w>h / roll_std_24h columns to `hourly`,
    built from target_col's own history (roll_mean/roll_std use shift(1)
    before rolling, so no leakage of the current hour into its own
    features). Mutates `hourly` in place and returns (lag_cols, roll_cols) -
    the generated column names in the order added, so callers can slot them
    straight into a feature_cols list, e.g.
    `feature_cols = lag_cols + roll_cols + [...other context features...]`.

    roll_std_24h is always built on a fixed 24h window regardless of
    `roll_windows`, matching every existing caller (occupancy/covid19/
    post_covid19/triage_occupancy all hardcode a 24h std window even when
    roll_windows itself is customised)."""
    lag_cols = []
    for lag in lag_hours:
        col = f"lag_{lag}h"
        hourly[col] = hourly[target_col].shift(lag)
        lag_cols.append(col)

    roll_cols = []
    for window in roll_windows:
        col = f"roll_mean_{window}h"
        hourly[col] = hourly[target_col].shift(1).rolling(window=window, min_periods=1).mean()
        roll_cols.append(col)

    hourly["roll_std_24h"] = hourly[target_col].shift(1).rolling(window=24, min_periods=1).std().fillna(0)
    roll_cols.append("roll_std_24h")

    return lag_cols, roll_cols


def missing_report(df):
    """Return a DataFrame of columns with missing values (count + pct), or None."""
    import pandas as pd

    missing = (
        pd.DataFrame({
            "Missing": df.isnull().sum(),
            "Pct (%)": (df.isnull().sum() / len(df) * 100).round(2),
        })
        .query("Missing > 0")
        .sort_values("Missing", ascending=False)
    )
    return missing


def decode_label_encoded(series, domain):
    """preprocessing.py's final step runs sklearn's LabelEncoder over every
    categorical column, so data/processed/processed_merged_dataset.csv has
    e.g. season/EdLocationName_base/day_of_week stored as integer codes, not
    strings. LabelEncoder assigns codes in sorted order of the unique input
    values, so the mapping can be reconstructed exactly from just the set of
    possible category values (the "domain"), without needing the original
    unencoded rows. If `series` isn't numeric (i.e. wasn't encoded - e.g. an
    older/un-encoded file), it is returned unchanged.
    """
    import pandas as pd

    if pd.api.types.is_numeric_dtype(series):
        mapping = {i: v for i, v in enumerate(sorted(domain))}
        return series.map(mapping)
    return series


def save_table_as_image(df, directory, filename, title=None, col_widths=None):
    """Render a small DataFrame as a matplotlib table image (for summary-stats
    figures that are easy to drop straight into a thesis chapter)."""
    n_rows, n_cols = df.shape
    fig_height = 0.45 * (n_rows + 1) + 0.5
    fig, ax = plt.subplots(figsize=(max(10, 1.4 * n_cols), fig_height))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=13, pad=14)

    tbl = ax.table(
        cellText=df.values,
        rowLabels=df.index,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)
    save_plot(directory, filename)
