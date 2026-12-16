"""
=============================================================================
  REFIT PREPROCESSING PIPELINE
  -----------------------------
  Reads REFIT smart home data and produces combined CSVs compatible with
  the Plegma model for generalization testing.

  APPLIANCES HANDLED:
    FRIDGE          — Fridge, Fridge-Freezer, Fridge & Freezer (summed if multiple)
    WASHING_MACHINE — Washing Machine only (not Washer Dryer)

  SKIPPED HOUSES: 11, 12, 13, 21 (solar panels / unreliable data)
  SKIPPED APPLIANCES: AC, WATER_HEATER (no equivalent in REFIT)

  OUTPUT → refit_preprocessed/
               combined_FRIDGE_refit.csv
               combined_WASHING_MACHINE_refit.csv

  These files mirror the Plegma combined CSVs exactly (same columns)
  so the trained Plegma model can predict on them directly.
=============================================================================
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from datetime import timedelta

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

REFIT_ROOT   = Path(r"C:\Users\iMohamed\Desktop\Projects\Grad Project\REFIT_Dataset")
PLEGMA_DIR   = Path("preprocessed_data")   # to load synthetic temp model features
OUTPUT_DIR   = Path("refit_preprocessed")

SKIP_HOUSES  = {11, 12, 13, 21}

# Canonical appliance mapping per house
# Format: {house_num: {canonical: [col_indices_1based]}}
# Multiple columns = sum them (e.g. 2 fridges in same house)
REFIT_APPLIANCE_MAP = {
    1:  {"FRIDGE": [1],       "WASHING_MACHINE": [5]},
    2:  {"FRIDGE": [1],       "WASHING_MACHINE": [2]},
    3:  {"FRIDGE": [2],       "WASHING_MACHINE": [6]},
    4:  {"FRIDGE": [1,2,3],   "WASHING_MACHINE": [4,5]},
    5:  {"FRIDGE": [1],       "WASHING_MACHINE": [3]},
    6:  {                      "WASHING_MACHINE": [2]},
    7:  {"FRIDGE": [1],       "WASHING_MACHINE": [5]},
    8:  {"FRIDGE": [1],       "WASHING_MACHINE": [4]},
    9:  {"FRIDGE": [1],       "WASHING_MACHINE": [3]},
    10: {"FRIDGE": [4],       "WASHING_MACHINE": [5]},
    15: {"FRIDGE": [1],       "WASHING_MACHINE": [3]},
    16: {"FRIDGE": [1,2],     "WASHING_MACHINE": [5]},
    17: {"FRIDGE": [2],       "WASHING_MACHINE": [4]},
    18: {"FRIDGE": [1,2,3],   "WASHING_MACHINE": [5]},
    19: {"FRIDGE": [1],       "WASHING_MACHINE": [2]},
    20: {"FRIDGE": [1],       "WASHING_MACHINE": [4]},
}

# Default UK rated wattages (W)
UK_WATTAGE = {
    "FRIDGE"          : 150,
    "WASHING_MACHINE" : 2000,
}

# Threshold (W) — power above this = device ON
UK_THRESHOLD = {
    "FRIDGE"          : 10,
    "WASHING_MACHINE" : 50,
}

# Minimum month coverage to include
MIN_MONTH_COVERAGE = 0.5

# Minimum average monthly kWh to keep a house (ghost appliance filter)
MIN_AVG_KWH = 0.1

# Active threshold for active_min computation
ACTIVE_MIN_THRESHOLD = 1.0

# Base temperature for degree days
BASE_TEMP = 18.0

# UK indoor humidity default
UK_INT_HUMIDITY = 65.0

# Seasons
SEASONS = {12:0, 1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:3, 10:3, 11:3}

# Loughborough UK monthly climate averages
UK_CLIMATE = {
    1:  {"mean": 3.5,  "max": 6.5,  "min": 0.5,  "humidity": 82},
    2:  {"mean": 3.8,  "max": 7.0,  "min": 0.6,  "humidity": 78},
    3:  {"mean": 6.2,  "max": 10.0, "min": 2.4,  "humidity": 74},
    4:  {"mean": 8.5,  "max": 13.0, "min": 4.0,  "humidity": 71},
    5:  {"mean": 11.8, "max": 16.5, "min": 7.1,  "humidity": 70},
    6:  {"mean": 14.7, "max": 19.5, "min": 9.9,  "humidity": 69},
    7:  {"mean": 16.8, "max": 21.5, "min": 12.1, "humidity": 70},
    8:  {"mean": 16.6, "max": 21.3, "min": 11.9, "humidity": 71},
    9:  {"mean": 13.8, "max": 18.0, "min": 9.6,  "humidity": 75},
    10: {"mean": 10.2, "max": 14.0, "min": 6.4,  "humidity": 80},
    11: {"mean": 6.4,  "max": 9.5,  "min": 3.3,  "humidity": 82},
    12: {"mean": 4.1,  "max": 7.0,  "min": 1.2,  "humidity": 83},
}

# =============================================================================
#  SYNTHETIC TEMPERATURE MODEL (trained on Plegma)
# =============================================================================

def build_synth_temp_model_from_plegma() -> LinearRegression | None:
    """
    Load Plegma combined CSVs and train internal_temp = f(external_temp, season)
    regression. Used to estimate indoor temperature for REFIT houses.
    """
    frames = []
    for csv in PLEGMA_DIR.glob("combined_*.csv"):
        try:
            df = pd.read_csv(csv)
            if "int_temp_mean" in df.columns and "ext_temp_mean" in df.columns:
                sub = df[["int_temp_mean","ext_temp_mean","season"]].dropna()
                frames.append(sub)
        except:
            pass

    if not frames:
        print("  [WARN] Could not load Plegma data for synthetic temp model")
        return None

    combined = pd.concat(frames, ignore_index=True)
    X = combined[["ext_temp_mean","season"]].values
    y = combined["int_temp_mean"].values
    model = LinearRegression()
    model.fit(X, y)
    print(f"  Synthetic temp model trained on {len(combined)} Plegma monthly rows")
    return model


def estimate_internal_temp(month: int, synth_model: LinearRegression | None) -> float:
    """Estimate monthly indoor temperature using UK external temp + season."""
    ext_temp = UK_CLIMATE[month]["mean"]
    season   = SEASONS[month]
    if synth_model is not None:
        return float(synth_model.predict([[ext_temp, season]])[0])
    return ext_temp + 3.0   # fallback: indoor ~3°C warmer than outdoor


# =============================================================================
#  LOAD REFIT HOUSE CSV
# =============================================================================

def load_refit_house(house_num: int) -> pd.DataFrame | None:
    """Load a REFIT house CSV, parse timestamp, return raw DataFrame."""
    path = REFIT_ROOT / f"House_{house_num}.csv"
    if not path.exists():
        print(f"  [WARN] File not found: {path}")
        return None
    try:
        df = pd.read_csv(path, low_memory=False)
        # Detect timestamp column
        ts_col = df.columns[0]
        df[ts_col] = pd.to_datetime(df[ts_col], dayfirst=True, errors="coerce")
        df = df.rename(columns={ts_col: "timestamp"})
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
        df = df.reset_index(drop=True)
        print(f"  Loaded House_{house_num}: {len(df):,} rows  "
              f"({df['timestamp'].min().date()} → {df['timestamp'].max().date()})")
        return df
    except Exception as e:
        print(f"  [ERROR] House_{house_num}: {e}")
        return None


# =============================================================================
#  DETECT SAMPLING RATE
# =============================================================================

def detect_sample_sec(df: pd.DataFrame) -> int:
    """Detect median sampling interval in seconds from timestamp diffs."""
    diffs = df["timestamp"].diff().dt.total_seconds().dropna()
    median_sec = int(diffs.median())
    return max(1, median_sec)


# =============================================================================
#  COMPUTE HOURLY KWH + ACTIVE MINUTES
# =============================================================================

def compute_hourly(df: pd.DataFrame, power_cols: list,
                   threshold_w: float, sample_sec: int) -> pd.DataFrame:
    """
    Sum specified power columns, then resample to hourly:
      kwh        = sum(watts × sample_sec) / 3_600_000
      active_min = count of windows above threshold × (sample_sec / 60)
    """
    work = df[["timestamp"] + power_cols].copy()
    for col in power_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0).clip(lower=0)

    work["_power"] = work[power_cols].sum(axis=1)
    work = work.set_index("timestamp")

    kwh_h    = (work["_power"] * sample_sec / 3_600_000).resample("h").sum()
    active_h = (work["_power"] > threshold_w).resample("h").sum() * (sample_sec / 60)

    result = pd.DataFrame({"kwh": kwh_h, "active_min": active_h})
    result.index.name = "timestamp"
    return result.reset_index()


# =============================================================================
#  AC SESSION FEATURES (for completeness — same as Plegma preprocessing)
# =============================================================================

def compute_ac_session_features(month_data: pd.DataFrame,
                                  min_gap_hours: int = 3) -> dict:
    is_on = (month_data["active_min"] > 0).astype(int).values
    if is_on.sum() == 0:
        return {"avg_hours_between_sessions": np.nan,
                "avg_session_length_hours": np.nan, "n_ac_sessions": 0}
    sessions, in_session, session_start, off_count = [], False, 0, 0
    for i, val in enumerate(is_on):
        if val == 1:
            if not in_session:
                session_start, in_session = i, True
            off_count = 0
        else:
            if in_session:
                off_count += 1
                if off_count >= min_gap_hours:
                    sessions.append((session_start, i - min_gap_hours))
                    in_session, off_count = False, 0
    if in_session:
        sessions.append((session_start, len(is_on) - 1))
    if not sessions:
        return {"avg_hours_between_sessions": np.nan,
                "avg_session_length_hours": np.nan, "n_ac_sessions": 0}
    lengths = [e - s + 1 for s, e in sessions]
    gaps    = [sessions[i][0] - sessions[i-1][1] - 1
               for i in range(1, len(sessions))
               if sessions[i][0] - sessions[i-1][1] - 1 > 0]
    return {
        "avg_hours_between_sessions": float(np.mean(gaps)) if gaps else np.nan,
        "avg_session_length_hours"  : float(np.mean(lengths)),
        "n_ac_sessions"             : len(sessions),
    }


# =============================================================================
#  DAYS SINCE LAST USE
# =============================================================================

def compute_days_since_last_use(daily: pd.DataFrame,
                                 month_start: pd.Timestamp) -> float:
    prior     = daily[daily["date"] < month_start]
    if prior.empty:
        return np.nan
    used_days = prior[prior["daily_active_min"] > 1.0]["date"]
    if used_days.empty:
        return np.nan
    return float((month_start - used_days.max()).days)


# =============================================================================
#  ENGINEER MONTHLY FEATURES
# =============================================================================

def engineer_monthly(hourly: pd.DataFrame, canonical: str,
                      house_id: str, synth_model) -> pd.DataFrame:
    """
    Produce one row per month with all features matching Plegma combined CSV.
    Environmental features come from UK climate hardcoded values.
    Socio features are all NaN (not available for REFIT).
    """
    hourly = hourly.copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"])
    hourly["yearmonth"] = hourly["timestamp"].dt.to_period("M")
    hourly["date"]      = hourly["timestamp"].dt.date
    hourly["hour"]      = hourly["timestamp"].dt.hour
    hourly["weekday"]   = hourly["timestamp"].dt.weekday
    hourly["month"]     = hourly["timestamp"].dt.month
    hourly["season"]    = hourly["month"].map(SEASONS)
    hourly["is_on"]     = (hourly["active_min"] > 0).astype(int)

    # Daily aggregates for off-streak and days_since_last_use
    daily = hourly.groupby("date").agg(
        daily_kwh       =("kwh", "sum"),
        daily_active_min=("active_min", "sum"),
    ).reset_index()
    daily["date"]       = pd.to_datetime(daily["date"])
    daily["is_off_day"] = (daily["daily_active_min"] <= ACTIVE_MIN_THRESHOLD).astype(int)

    all_months   = sorted(hourly["yearmonth"].unique())
    monthly_kwh  = hourly.groupby("yearmonth")["kwh"].sum()
    monthly_amin = hourly.groupby("yearmonth")["active_min"].sum()

    rows = []

    for idx, ym in enumerate(all_months):
        mask       = hourly["yearmonth"] == ym
        month_data = hourly[mask]
        if len(month_data) == 0:
            continue

        expected_hours = pd.Period(ym, freq="M").days_in_month * 24
        actual_hours   = len(month_data)
        coverage       = actual_hours / expected_hours
        if coverage < MIN_MONTH_COVERAGE:
            continue

        dt         = ym.to_timestamp()
        month_num  = dt.month
        season_num = SEASONS[month_num]
        kwh_total  = float(month_data["kwh"].sum())
        amin_total = float(month_data["active_min"].sum())
        is_device_off = 1 if kwh_total == 0 else 0

        # Lag features
        def get_lag(n):
            if idx < n:
                return np.nan
            return float(monthly_kwh.get(all_months[idx - n], np.nan))

        kwh_lag1 = get_lag(1)
        kwh_lag2 = get_lag(2)
        kwh_lag3 = get_lag(3)

        same_month_ly = next(
            (float(monthly_kwh[m]) for m in all_months
             if m.month == month_num and m.year == ym.year - 1), np.nan)

        lag_vals  = [get_lag(k) for k in range(1,4) if not np.isnan(get_lag(k))]
        roll_mean = float(np.mean(lag_vals)) if lag_vals else np.nan
        roll_std  = float(np.std(lag_vals))  if len(lag_vals) > 1 else np.nan

        # Time features
        month_dates = pd.date_range(dt, periods=pd.Period(ym, freq="M").days_in_month)
        n_weekdays  = sum(1 for d in month_dates if d.weekday() < 5)
        n_weekends  = sum(1 for d in month_dates if d.weekday() >= 5)
        is_summer   = 1 if season_num == 2 else 0
        is_winter   = 1 if season_num == 0 else 0

        # Environmental — from UK climate hardcoded values
        clim         = UK_CLIMATE[month_num]
        ext_temp_mean = clim["mean"]
        ext_temp_max  = clim["max"]
        ext_temp_min  = clim["min"]
        ext_temp_std  = (clim["max"] - clim["min"]) / 4.0  # estimate
        ext_hum_mean  = float(clim["humidity"])
        int_temp_mean = estimate_internal_temp(month_num, synth_model)
        int_hum_mean  = UK_INT_HUMIDITY

        # Degree days
        dm  = daily[daily["date"].dt.to_period("M") == ym]
        cdd = max(0.0, (ext_temp_mean - BASE_TEMP) * pd.Period(ym, freq="M").days_in_month)
        hdd = max(0.0, (BASE_TEMP - ext_temp_mean) * pd.Period(ym, freq="M").days_in_month)

        # Behavioral features
        on_hours       = month_data[month_data["is_on"] == 1]
        n_active_days  = int(month_data.groupby("date")["is_on"].max().sum())
        n_off_days_m   = pd.Period(ym, freq="M").days_in_month - n_active_days
        avg_daily_amin = float(on_hours["active_min"].sum() / n_active_days) \
                         if n_active_days > 0 else 0.0
        peak_hour      = int(on_hours.groupby("hour")["active_min"].sum().idxmax()) \
                         if len(on_hours) > 0 else -1
        total_amin     = month_data["active_min"].sum()
        weekend_amin   = month_data[month_data["weekday"] >= 5]["active_min"].sum()
        weekend_ratio  = float(weekend_amin / total_amin) if total_amin > 0 else 0.0

        # Off streak
        dm_off = dm["is_off_day"].values if len(dm) else np.array([])
        max_off_streak, cur_streak = 0, 0
        for v in dm_off:
            if v == 1:
                cur_streak += 1
                max_off_streak = max(max_off_streak, cur_streak)
            else:
                cur_streak = 0

        # Days since last use
        month_start      = ym.to_timestamp()
        days_since       = compute_days_since_last_use(daily, month_start)

        # AC session features (always computed, NaN for non-AC)
        ac_feats = compute_ac_session_features(month_data)

        # Hardware
        rated_w   = UK_WATTAGE.get(canonical, np.nan)
        threshold = UK_THRESHOLD.get(canonical, np.nan)

        row = {
            "house_id"                    : house_id,
            "appliance"                   : canonical,
            "yearmonth"                   : str(ym),
            "month"                       : month_num,
            "season"                      : season_num,
            "is_summer"                   : is_summer,
            "is_winter"                   : is_winter,
            "days_in_month"               : pd.Period(ym, freq="M").days_in_month,
            "n_weekdays"                  : n_weekdays,
            "n_weekends"                  : n_weekends,
            "coverage_pct"                : round(coverage * 100, 1),
            "kwh_total"                   : kwh_total,
            "active_min_total"            : amin_total,
            "is_device_off"               : is_device_off,
            "kwh_lag1"                    : kwh_lag1,
            "kwh_lag2"                    : kwh_lag2,
            "kwh_lag3"                    : kwh_lag3,
            "kwh_same_month_ly"           : same_month_ly,
            "kwh_roll3_mean"              : roll_mean,
            "kwh_roll3_std"               : roll_std,
            "ext_temp_mean"               : ext_temp_mean,
            "ext_temp_max"                : ext_temp_max,
            "ext_temp_min"                : ext_temp_min,
            "ext_temp_std"                : ext_temp_std,
            "int_temp_mean"               : int_temp_mean,
            "int_hum_mean"                : int_hum_mean,
            "ext_hum_mean"                : ext_hum_mean,
            "cooling_degree_days"         : cdd,
            "heating_degree_days"         : hdd,
            "int_temp_synthetic"          : 1,   # all REFIT internal temps are synthetic
            "n_active_days"               : n_active_days,
            "n_off_days"                  : n_off_days_m,
            "longest_off_streak"          : max_off_streak,
            "avg_daily_amin_on"           : avg_daily_amin,
            "peak_hour"                   : peak_hour,
            "weekend_ratio"               : weekend_ratio,
            "rated_wattage"               : rated_w,
            "threshold_w"                 : threshold,
            "days_since_last_use"         : days_since,
            "avg_hours_between_sessions"  : ac_feats["avg_hours_between_sessions"],
            "avg_session_length_hours"    : ac_feats["avg_session_length_hours"],
            "n_ac_sessions"               : ac_feats["n_ac_sessions"],
            # Socio features — NaN for REFIT (not available)
            "house_usage_intensity"       : np.nan,  # filled later
            "is_vacant"                   : 0,
        }
        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
#  MAIN
# =============================================================================

def run_refit_preprocessing():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  REFIT PREPROCESSING PIPELINE")
    print(f"  Root  : {REFIT_ROOT}")
    print(f"  Skip  : Houses {sorted(SKIP_HOUSES)}")
    print(f"{'='*70}")

    # Build synthetic temperature model from Plegma data
    print(f"\n[1/3] Building synthetic temperature model from Plegma...")
    synth_model = build_synth_temp_model_from_plegma()

    # Process each house
    print(f"\n[2/3] Processing REFIT houses...")
    appliance_data = {"FRIDGE": [], "WASHING_MACHINE": []}

    valid_houses = [h for h in REFIT_APPLIANCE_MAP if h not in SKIP_HOUSES]

    for house_num in sorted(valid_houses):
        house_id = f"REFIT_House_{house_num:02d}"
        print(f"\n  --- {house_id} ---")

        raw = load_refit_house(house_num)
        if raw is None:
            continue

        sample_sec = detect_sample_sec(raw)
        print(f"  Sampling interval: {sample_sec}s")

        app_map = REFIT_APPLIANCE_MAP[house_num]

        for canonical, col_indices in app_map.items():
            # Build column names from indices
            power_cols = [f"Appliance{i}" for i in col_indices]

            # Check columns exist
            existing = [c for c in power_cols if c in raw.columns]
            if not existing:
                print(f"  [WARN] {canonical} columns not found: {power_cols}")
                continue

            print(f"  Processing {canonical} ({existing})...")

            try:
                hourly = compute_hourly(
                    raw, existing,
                    threshold_w=UK_THRESHOLD[canonical],
                    sample_sec=sample_sec
                )
            except Exception as e:
                print(f"  [ERROR] {canonical}: {e}")
                continue

            try:
                monthly = engineer_monthly(hourly, canonical, house_id, synth_model)
            except Exception as e:
                print(f"  [ERROR] feature engineering {canonical}: {e}")
                continue

            if monthly.empty:
                print(f"  [SKIP] No usable months for {canonical}")
                continue

            print(f"  -> {len(monthly)} months")
            appliance_data[canonical].append(monthly)

    # Combine and compute house_usage_intensity
    print(f"\n[3/3] Combining and saving...")
    for canonical, frames in appliance_data.items():
        if not frames:
            print(f"  [SKIP] No data for {canonical}")
            continue

        df = pd.concat(frames, ignore_index=True)

        # Ghost appliance filter
        house_avg    = df.groupby("house_id")["kwh_total"].mean()
        valid_houses_mask = house_avg[house_avg >= MIN_AVG_KWH].index
        removed      = set(df["house_id"].unique()) - set(valid_houses_mask)
        if removed:
            print(f"  Removed ghost houses for {canonical}: {sorted(removed)}")
        df = df[df["house_id"].isin(valid_houses_mask)].copy()

        # Compute house_usage_intensity from REFIT data itself
        global_avg  = df["kwh_total"].mean()
        house_int   = df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6)
        df["house_usage_intensity"] = df["house_id"].map(house_int)

        out_path = OUTPUT_DIR / f"combined_{canonical}_refit.csv"
        df.to_csv(out_path, index=False)

        n_houses = df["house_id"].nunique()
        n_months = len(df)
        print(f"  {canonical:<20} -> {out_path.name}  "
              f"({n_houses} houses, {n_months} months)")

    print(f"\n  All files saved to: {OUTPUT_DIR.resolve()}")
    print(f"\n{'='*70}")
    print(f"  REFIT PREPROCESSING COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_refit_preprocessing()
