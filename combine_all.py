"""
=============================================================================
  COMBINE ALL DATASETS
  --------------------
  Merges preprocessed CSVs from Plegma, DEDDIAG, ENERTALK, and UK-DALE
  into one unified training CSV per appliance.

  REFIT is permanently excluded — it is the pure test set.

  Output → combined_data/
              combined_FRIDGE_all.csv
              combined_WASHING_MACHINE_all.csv
              combined_WATER_HEATER_all.csv
              combined_AC_all.csv

  Steps:
    1. Load each dataset's CSVs
    2. Align columns (fill missing with NaN)
    3. Normalize house_usage_intensity within each dataset
    4. Concatenate and save
=============================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path

# =============================================================================
#  CONFIG
# =============================================================================

BASE = Path(r"W:\Projects\Grad Project")

SOURCES = {
    "PLEGMA"  : BASE / "preprocessed_data",
    "DEDDIAG" : BASE / "deddiag_preprocessed",
    "ENERTALK": BASE / "enertalk_preprocessed",
    "UKDALE"  : BASE / "ukdale_preprocessed",
}

FILE_PATTERNS = {
    "FRIDGE"          : {
        "PLEGMA"  : "combined_FRIDGE.csv",
        "DEDDIAG" : "combined_FRIDGE_deddiag.csv",
        "ENERTALK": "combined_FRIDGE_enertalk.csv",
        "UKDALE"  : "combined_FRIDGE_ukdale.csv",
    },
    "WASHING_MACHINE" : {
        "PLEGMA"  : "combined_WASHING_MACHINE.csv",
        "DEDDIAG" : "combined_WASHING_MACHINE_deddiag.csv",
        "ENERTALK": "combined_WASHING_MACHINE_enertalk.csv",
        "UKDALE"  : "combined_WASHING_MACHINE_ukdale.csv",
    },
    "WATER_HEATER"    : {
        "PLEGMA"  : "combined_WATER_HEATER.csv",
        "UKDALE"  : "combined_WATER_HEATER_ukdale.csv",
        # DEDDIAG and ENERTALK have no water heater data
    },
    "AC"              : {
        "PLEGMA"  : "combined_AC.csv",
        # Only Plegma has AC data
    },
}

OUTPUT_DIR = BASE / "combined_data"

# Columns to drop before saving (not useful for model training)
DROP_COLS = {"rated_wattage", "threshold_w", "int_temp_synthetic",
             "coverage_pct", "appliance"}

# The final ordered feature columns (must match what plegma_model.py expects)
FINAL_COLS = [
    # Identifiers
    "house_id", "dataset", "yearmonth",
    # Temporal
    "month", "season", "is_summer", "is_winter",
    "days_in_month", "n_weekdays", "n_weekends",
    # Target variables
    "kwh_total", "active_min_total",
    # Device state
    "is_device_off", "is_vacant",
    # Lag features
    "kwh_lag1", "kwh_lag2", "kwh_lag3",
    "kwh_same_month_ly", "kwh_roll3_mean", "kwh_roll3_std",
    # Temperature & climate
    "ext_temp_mean", "ext_temp_max", "ext_temp_min", "ext_temp_std",
    "int_temp_mean", "int_hum_mean", "ext_hum_mean",
    "cooling_degree_days", "heating_degree_days",
    # Usage patterns
    "n_active_days", "n_off_days", "longest_off_streak",
    "avg_daily_amin_on", "peak_hour", "weekend_ratio",
    "house_usage_intensity",
    # Appliance-specific features
    "days_since_last_use",           # WASHING_MACHINE
    "avg_hours_between_sessions",    # AC
    "avg_session_length_hours",      # AC
    "n_ac_sessions",                 # AC
]

# =============================================================================
#  HELPERS
# =============================================================================

def load_csv(path: Path, dataset_name: str) -> pd.DataFrame | None:
    if not path.exists():
        print(f"    [SKIP] Not found: {path.name}")
        return None
    try:
        df = pd.read_csv(path, low_memory=False)
        df["dataset"] = dataset_name
        print(f"    Loaded {path.name}: {len(df)} rows, {df['house_id'].nunique()} houses")
        return df
    except Exception as e:
        print(f"    [ERROR] {path.name}: {e}")
        return None


def normalize_house_usage_intensity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize house_usage_intensity within each dataset separately.
    Each house gets a value relative to the mean of its own dataset,
    so cross-dataset comparisons are meaningful.
    Formula: (house_mean_kwh - dataset_mean) / dataset_std
    Falls back to 0 if std is 0.
    """
    if "house_usage_intensity" not in df.columns:
        df["house_usage_intensity"] = np.nan
        return df

    result = df.copy()
    for dataset in result["dataset"].unique():
        mask = result["dataset"] == dataset
        vals = result.loc[mask, "house_usage_intensity"]
        mu  = vals.mean()
        std = vals.std()
        if std > 0:
            result.loc[mask, "house_usage_intensity"] = (vals - mu) / std
        else:
            result.loc[mask, "house_usage_intensity"] = 0.0

    return result


def align_columns(df: pd.DataFrame, final_cols: list) -> pd.DataFrame:
    """
    Keep only columns in final_cols, filling any missing ones with NaN.
    Preserves column order.
    """
    for col in final_cols:
        if col not in df.columns:
            df[col] = np.nan
    return df[final_cols]


def fix_plegma_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Plegma-specific fixes:
    - Add missing columns that other datasets have
    - Fix is_vacant (already present from label_vacant_months)
    - Ensure n_ac_sessions, days_since_last_use present
    """
    # Plegma has kwh_lag1/2/3 computed inline — verify present
    for lag in ["kwh_lag1", "kwh_lag2", "kwh_lag3", "kwh_roll3_mean", "kwh_roll3_std"]:
        if lag not in df.columns:
            df[lag] = np.nan

    # n_ac_sessions: Plegma uses 'n_sessions' key in its row dict
    # Check both possible names
    if "n_ac_sessions" not in df.columns and "n_sessions" in df.columns:
        df["n_ac_sessions"] = df["n_sessions"]
    elif "n_ac_sessions" not in df.columns:
        df["n_ac_sessions"] = np.nan

    # days_since_last_use
    if "days_since_last_use" not in df.columns:
        df["days_since_last_use"] = np.nan

    # is_vacant already added by label_vacant_months in plegma_preprocessing
    if "is_vacant" not in df.columns:
        df["is_vacant"] = 0

    return df

# =============================================================================
#  MAIN
# =============================================================================

def run_combine():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  COMBINE ALL DATASETS")
    print("=" * 70)

    for appliance, file_map in FILE_PATTERNS.items():
        print(f"\n--- {appliance} ---")
        frames = []

        for dataset_name, filename in file_map.items():
            src_dir = SOURCES[dataset_name]
            path    = src_dir / filename
            df = load_csv(path, dataset_name)
            if df is None:
                continue

            # Dataset-specific fixes
            if dataset_name == "PLEGMA":
                df = fix_plegma_columns(df)

            frames.append(df)

        if not frames:
            print(f"  No data found for {appliance} — skipping")
            continue

        # Concatenate all datasets
        combined = pd.concat(frames, ignore_index=True)

        # Normalize house_usage_intensity per dataset
        combined = normalize_house_usage_intensity(combined)

        # Align to final column set
        combined = align_columns(combined, FINAL_COLS)

        # Sort for reproducibility
        combined = combined.sort_values(["dataset", "house_id", "yearmonth"]).reset_index(drop=True)

        # Save
        out_path = OUTPUT_DIR / f"combined_{appliance}_all.csv"
        combined.to_csv(out_path, index=False)

        n_houses   = combined["house_id"].nunique()
        n_months   = len(combined)
        n_datasets = combined["dataset"].nunique()
        by_dataset = combined.groupby("dataset")["house_id"].nunique().to_dict()

        print(f"  -> {out_path.name}")
        print(f"     {n_months} rows | {n_houses} houses | {n_datasets} datasets")
        for ds, nh in sorted(by_dataset.items()):
            nm = len(combined[combined["dataset"] == ds])
            print(f"       {ds:<10}: {nh} houses, {nm} months")

    print(f"\n  All files saved to: {OUTPUT_DIR}")
    print("\n" + "=" * 70)
    print("  COMBINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_combine()
