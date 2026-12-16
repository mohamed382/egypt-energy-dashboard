"""
=============================================================================
  ENERTALK PREPROCESSING PIPELINE
  ---------------------------------
  Reads ENERTALK smart home data (South Korea, 2016-17) and produces
  combined CSVs compatible with the Plegma model.

  FORMAT:
    Structure : ENERTALK_DATASET/NN_enertalk_dataset/NN/YYYYMMDD/XX_appliance.parquet.gzip
    Columns   : active_power (W, float64), reactive_power, timestamp (unix ms float64)
    Sampling  : ~15 seconds

  APPLIANCE MAPPING:
    fridge, kimchi-fridge → FRIDGE  (summed if both present in same house)
    washing-machine       → WASHING_MACHINE
    Skip: TV, rice-cooker, microwave, water-purifier, etc.

  SKIP: House 11 (no target appliances)

  OUTPUT → enertalk_preprocessed/
               combined_FRIDGE_enertalk.csv
               combined_WASHING_MACHINE_enertalk.csv
=============================================================================
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

ENERTALK_ROOT = Path(r"W:\PROJECTS\GRAD PROJECT\ORIGINAL_DATASETS\ENERTALK_DATASET")
PLEGMA_DIR    = Path(r"W:\PROJECTS\GRAD PROJECT\ORIGINAL_DATASETS\PLEGMADATASET_CLEAN")  # Not used for temp model
OUTPUT_DIR    = Path("enertalk_preprocessed")

MIN_MONTH_COVERAGE = 0.4    # lower than other datasets due to sparse days
MIN_AVG_KWH        = 0.1
MIN_MONTHS         = 2      # lower threshold — most houses only have 2-4 months
ACTIVE_MIN_THRESH  = 1.0
BASE_TEMP          = 18.0
UK_INT_HUMIDITY    = 65.0   # reused; Korean indoor ~similar

# Canonical appliance filename keywords → canonical name
CANONICAL_MAP = {
    "fridge":          "FRIDGE",
    "kimchi-fridge":   "FRIDGE",
    "washing-machine": "WASHING_MACHINE",
}

# Default Korean wattages
KR_WATTAGE   = {"FRIDGE": 150, "WASHING_MACHINE": 2000}
KR_THRESHOLD = {"FRIDGE": 10_000, "WASHING_MACHINE": 50}  # FRIDGE=mW threshold, WASHER=W threshold
# ENERTALK unit varies by appliance channel:
#   FRIDGE (kimchi-fridge): milliwatts → divisor 3_600_000_000
#   WASHING_MACHINE:        watts      → divisor 3_600_000
KR_UNIT_DIVISOR = {"FRIDGE": 3_600_000_000, "WASHING_MACHINE": 3_600_000}

SEASONS = {12:0, 1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:3, 10:3, 11:3}

# Seoul, South Korea monthly climate averages
SEOUL_CLIMATE = {
    1:  {"mean": -2.5, "max": 1.5,  "min": -6.5, "humidity": 58},
    2:  {"mean": 0.4,  "max": 4.7,  "min": -3.5, "humidity": 57},
    3:  {"mean": 6.4,  "max": 11.2, "min": 1.8,  "humidity": 58},
    4:  {"mean": 13.0, "max": 18.5, "min": 7.5,  "humidity": 57},
    5:  {"mean": 18.6, "max": 24.0, "min": 13.2, "humidity": 61},
    6:  {"mean": 23.2, "max": 28.0, "min": 18.4, "humidity": 72},
    7:  {"mean": 26.7, "max": 29.7, "min": 23.6, "humidity": 81},
    8:  {"mean": 27.5, "max": 30.9, "min": 24.2, "humidity": 79},
    9:  {"mean": 21.8, "max": 26.5, "min": 17.2, "humidity": 70},
    10: {"mean": 14.8, "max": 20.5, "min": 9.2,  "humidity": 61},
    11: {"mean": 6.5,  "max": 11.5, "min": 1.5,  "humidity": 62},
    12: {"mean": -0.2, "max": 4.2,  "min": -4.5, "humidity": 59},
}

# =============================================================================
#  SYNTHETIC TEMPERATURE MODEL
# =============================================================================

def build_synth_temp_model():
    return None  # Not used — internal temp estimated from climate data directly


def estimate_int_temp(month: int, model=None) -> float:
    """Estimate indoor temperature: outdoor mean + fixed offset.
    Independent of Plegma data — no cross-dataset leakage.
    """
    ext = SEOUL_CLIMATE[month]["mean"]
    return ext + 4.0  # Standard indoor/outdoor offset for temperate climates


# =============================================================================
#  LOAD ALL DAILY PARQUET FILES FOR ONE APPLIANCE TYPE IN ONE HOUSE
# =============================================================================

def load_house_appliance(house_dir: Path, canonical: str) -> pd.DataFrame | None:
    """
    Scan all date subfolders in house_dir, collect parquet files whose
    filename contains any keyword mapping to canonical, concatenate into
    one DataFrame with columns [timestamp, active_power].
    For FRIDGE, sum fridge + kimchi-fridge per timestamp bucket.
    """
    keywords = [k for k, v in CANONICAL_MAP.items() if v == canonical]

    daily_frames = []
    date_dirs = sorted(house_dir.iterdir())

    for date_dir in date_dirs:
        if not date_dir.is_dir():
            continue
        # Collect matching parquet files for this day
        day_series = {}  # keyword → DataFrame
        for pf in date_dir.glob("*.parquet.gzip"):
            stem = pf.stem.replace(".parquet", "")
            # filename format: NN_appliance-name
            parts = stem.split("_", 1)
            if len(parts) < 2:
                continue
            app_name = parts[1]  # e.g. "kimchi-fridge"
            if app_name in keywords:
                try:
                    df = pd.read_parquet(pf)
                    if "active_power" not in df.columns or "timestamp" not in df.columns:
                        continue
                    df = df[["active_power", "timestamp"]].copy()
                    df["active_power"] = pd.to_numeric(df["active_power"], errors="coerce").fillna(0).clip(lower=0)
                    df["timestamp"]    = pd.to_numeric(df["timestamp"], errors="coerce")
                    df = df.dropna(subset=["timestamp"])
                    day_series[app_name] = df
                except Exception as e:
                    print(f"      [WARN] {pf.name}: {e}")

        if not day_series:
            continue

        # If multiple files (fridge + kimchi-fridge), resample both to 15s then sum
        if len(day_series) == 1:
            combined = list(day_series.values())[0].copy()
        else:
            # Align on 15-second buckets and sum
            resampled = []
            for kw, df in day_series.items():
                df["ts_bucket"] = (df["timestamp"] // 15000).astype(int)
                agg = df.groupby("ts_bucket")["active_power"].sum().reset_index()
                agg["timestamp"] = agg["ts_bucket"] * 15000.0
                resampled.append(agg[["timestamp","active_power"]])
            merged = resampled[0].set_index("timestamp")
            for r in resampled[1:]:
                merged = merged.add(r.set_index("timestamp"), fill_value=0)
            combined = merged.reset_index()

        daily_frames.append(combined)

    if not daily_frames:
        return None

    all_data = pd.concat(daily_frames, ignore_index=True)
    all_data = all_data.sort_values("timestamp").reset_index(drop=True)
    # Convert unix ms to datetime
    all_data["timestamp"] = pd.to_datetime(all_data["timestamp"], unit="ms", errors="coerce")
    all_data = all_data.dropna(subset=["timestamp"])
    return all_data[["timestamp","active_power"]]

# =============================================================================
#  COMPUTE HOURLY KWH + ACTIVE MINUTES
# =============================================================================

def compute_hourly(raw: pd.DataFrame, threshold_w: float,
                   sample_sec: int = 15, unit_divisor: int = 3_600_000_000) -> pd.DataFrame:
    """
    Compute hourly kWh and active minutes from raw power data.
    Detects actual sample interval from timestamps to avoid hardcoded sample_sec errors.
    Works for both sub-second (ENERTALK ~0.07s) and 15s sampled data.
    """
    work = raw.copy().sort_values("timestamp")
    work = work.set_index("timestamp")

    # Detect actual median sample interval in seconds
    ts_diff = work.index.to_series().diff().dt.total_seconds().dropna()
    median_interval = float(ts_diff.median()) if len(ts_diff) > 0 else sample_sec
    # Clamp to reasonable range (0.01s to 60s)
    median_interval = max(0.01, min(60.0, median_interval))

    # kWh: power(W) * interval(s) / 3_600_000 — works regardless of unit
    # For mW data: first convert to W by dividing by 1000
    # unit_divisor encodes both the unit conversion and Wh→kWh:
    #   mW data: 3_600_000_000 = 1000 (mW→W) * 3_600_000 (W*s→kWh)
    #   W  data: 3_600_000     = 3_600_000 (W*s→kWh)
    kwh_h    = (work["active_power"] * median_interval / unit_divisor).resample("h").sum()
    active_h = (work["active_power"] > threshold_w).resample("h").sum() * (median_interval / 60)

    result = pd.DataFrame({"kwh": kwh_h, "active_min": active_h})
    result.index.name = "timestamp"
    return result.reset_index()

# =============================================================================
#  AC SESSION FEATURES
# =============================================================================

def compute_ac_session_features(month_data, min_gap_hours=3):
    is_on = (month_data["active_min"] > 0).astype(int).values
    if is_on.sum() == 0:
        return {"avg_hours_between_sessions": np.nan, "avg_session_length_hours": np.nan, "n_ac_sessions": 0}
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
        return {"avg_hours_between_sessions": np.nan, "avg_session_length_hours": np.nan, "n_ac_sessions": 0}
    lengths = [e - s + 1 for s, e in sessions]
    gaps    = [sessions[i][0] - sessions[i-1][1] - 1 for i in range(1, len(sessions)) if sessions[i][0] - sessions[i-1][1] - 1 > 0]
    return {"avg_hours_between_sessions": float(np.mean(gaps)) if gaps else np.nan,
            "avg_session_length_hours": float(np.mean(lengths)), "n_ac_sessions": len(sessions)}

def compute_days_since_last_use(daily, month_start):
    prior = daily[daily["date"] < month_start]
    if prior.empty: return np.nan
    used  = prior[prior["daily_active_min"] > 1.0]["date"]
    if used.empty: return np.nan
    return float((month_start - used.max()).days)

# =============================================================================
#  ENGINEER MONTHLY FEATURES
# =============================================================================

def engineer_monthly(hourly: pd.DataFrame, canonical: str, house_id: str, synth_model) -> pd.DataFrame:
    hourly = hourly.copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"])
    hourly["yearmonth"] = hourly["timestamp"].dt.to_period("M")
    hourly["date"]      = hourly["timestamp"].dt.date
    hourly["hour"]      = hourly["timestamp"].dt.hour
    hourly["weekday"]   = hourly["timestamp"].dt.weekday
    hourly["month"]     = hourly["timestamp"].dt.month
    hourly["season"]    = hourly["month"].map(SEASONS)
    hourly["is_on"]     = (hourly["active_min"] > 0).astype(int)

    daily = hourly.groupby("date").agg(
        daily_kwh        =("kwh", "sum"),
        daily_active_min =("active_min", "sum"),
    ).reset_index()
    daily["date"]       = pd.to_datetime(daily["date"])
    daily["is_off_day"] = (daily["daily_active_min"] <= ACTIVE_MIN_THRESH).astype(int)

    all_months   = sorted(hourly["yearmonth"].unique())
    monthly_kwh  = hourly.groupby("yearmonth")["kwh"].sum()

    rows = []
    for idx, ym in enumerate(all_months):
        mask       = hourly["yearmonth"] == ym
        month_data = hourly[mask]
        if len(month_data) == 0:
            continue

        expected_hours = pd.Period(ym, freq="M").days_in_month * 24
        coverage       = len(month_data) / expected_hours
        if coverage < MIN_MONTH_COVERAGE:
            continue

        dt         = ym.to_timestamp()
        month_num  = dt.month
        season_num = SEASONS[month_num]
        kwh_total  = float(month_data["kwh"].sum())
        amin_total = float(month_data["active_min"].sum())

        def get_lag(n):
            if idx < n: return np.nan
            return float(monthly_kwh.get(all_months[idx-n], np.nan))

        kwh_lag1 = get_lag(1); kwh_lag2 = get_lag(2); kwh_lag3 = get_lag(3)
        same_month_ly = next((float(monthly_kwh[m]) for m in all_months if m.month==month_num and m.year==ym.year-1), np.nan)
        lag_vals  = [get_lag(k) for k in range(1,4) if not np.isnan(get_lag(k))]
        roll_mean = float(np.mean(lag_vals)) if lag_vals else np.nan
        roll_std  = float(np.std(lag_vals))  if len(lag_vals) > 1 else np.nan

        month_dates = pd.date_range(dt, periods=pd.Period(ym,freq="M").days_in_month)
        n_weekdays  = sum(1 for d in month_dates if d.weekday() < 5)
        n_weekends  = sum(1 for d in month_dates if d.weekday() >= 5)

        clim           = SEOUL_CLIMATE[month_num]
        ext_temp_mean  = clim["mean"]
        int_temp_mean  = estimate_int_temp(month_num, synth_model)
        ext_hum_mean   = float(clim["humidity"])

        cdd = max(0.0, (ext_temp_mean - BASE_TEMP) * pd.Period(ym,freq="M").days_in_month)
        hdd = max(0.0, (BASE_TEMP - ext_temp_mean) * pd.Period(ym,freq="M").days_in_month)

        on_hours      = month_data[month_data["is_on"] == 1]
        n_active_days = int(month_data.groupby("date")["is_on"].max().sum())
        n_off_days_m  = pd.Period(ym,freq="M").days_in_month - n_active_days
        avg_daily_amin = float(on_hours["active_min"].sum() / n_active_days) if n_active_days > 0 else 0.0
        peak_hour      = int(on_hours.groupby("hour")["active_min"].sum().idxmax()) if len(on_hours) > 0 else -1
        total_amin     = month_data["active_min"].sum()
        weekend_amin   = month_data[month_data["weekday"] >= 5]["active_min"].sum()
        weekend_ratio  = float(weekend_amin / total_amin) if total_amin > 0 else 0.0

        dm  = daily[daily["date"].dt.to_period("M") == ym]
        dm_off = dm["is_off_day"].values if len(dm) else np.array([])
        max_off_streak, cur_streak = 0, 0
        for v in dm_off:
            cur_streak = (cur_streak + 1) if v == 1 else 0
            max_off_streak = max(max_off_streak, cur_streak)

        month_start  = ym.to_timestamp()
        days_since   = compute_days_since_last_use(daily, month_start)
        ac_feats     = compute_ac_session_features(month_data)

        rows.append({
            "house_id"                   : house_id,
            "appliance"                  : canonical,
            "yearmonth"                  : str(ym),
            "month"                      : month_num,
            "season"                     : season_num,
            "is_summer"                  : 1 if season_num == 2 else 0,
            "is_winter"                  : 1 if season_num == 0 else 0,
            "days_in_month"              : pd.Period(ym,freq="M").days_in_month,
            "n_weekdays"                 : n_weekdays,
            "n_weekends"                 : n_weekends,
            "coverage_pct"               : round(coverage*100, 1),
            "kwh_total"                  : kwh_total,
            "active_min_total"           : amin_total,
            "is_device_off"              : 1 if kwh_total == 0 else 0,
            "kwh_lag1"                   : kwh_lag1,
            "kwh_lag2"                   : kwh_lag2,
            "kwh_lag3"                   : kwh_lag3,
            "kwh_same_month_ly"          : same_month_ly,
            "kwh_roll3_mean"             : roll_mean,
            "kwh_roll3_std"              : roll_std,
            "ext_temp_mean"              : ext_temp_mean,
            "ext_temp_max"               : clim["max"],
            "ext_temp_min"               : clim["min"],
            "ext_temp_std"               : (clim["max"] - clim["min"]) / 4.0,
            "int_temp_mean"              : int_temp_mean,
            "int_hum_mean"               : UK_INT_HUMIDITY,
            "ext_hum_mean"               : ext_hum_mean,
            "cooling_degree_days"        : cdd,
            "heating_degree_days"        : hdd,
            "int_temp_synthetic"         : 1,
            "n_active_days"              : n_active_days,
            "n_off_days"                 : n_off_days_m,
            "longest_off_streak"         : max_off_streak,
            "avg_daily_amin_on"          : avg_daily_amin,
            "peak_hour"                  : peak_hour,
            "weekend_ratio"              : weekend_ratio,
            "rated_wattage"              : KR_WATTAGE.get(canonical, np.nan),
            "threshold_w"                : KR_THRESHOLD.get(canonical, np.nan),
            "days_since_last_use"        : days_since,
            "avg_hours_between_sessions" : ac_feats["avg_hours_between_sessions"],
            "avg_session_length_hours"   : ac_feats["avg_session_length_hours"],
            "n_ac_sessions"              : ac_feats["n_ac_sessions"],
            "house_usage_intensity"      : np.nan,
            "is_vacant"                  : 0,
        })

    return pd.DataFrame(rows)

# =============================================================================
#  MAIN
# =============================================================================

def run_enertalk_preprocessing():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  ENERTALK PREPROCESSING PIPELINE")
    print(f"  Root: {ENERTALK_ROOT}")
    print(f"{'='*70}")

    print(f"\n[1/3] Building synthetic temperature model from Plegma...")
    synth_model = None  # Internal temp computed from climate data directly

    print(f"\n[2/3] Processing ENERTALK houses...")
    appliance_data = {"FRIDGE": [], "WASHING_MACHINE": []}

    # Discover all house dataset folders: NN_enertalk_dataset/NN/
    # List all dataset folders for verification
    all_dirs = sorted([d for d in ENERTALK_ROOT.iterdir() if d.is_dir()])
    print(f"  Found {len(all_dirs)} dataset folders: {[d.name for d in all_dirs]}")

    for dataset_dir in all_dirs:
        # dataset_dir = e.g. 00_enertalk_dataset
        house_num_str = dataset_dir.name.split("_")[0]  # "00"
        if house_num_str == "11":
            print(f"  Skipping House 11 (no target appliances)")
            continue

        # Find the inner house folder
        inner_dirs = [d for d in dataset_dir.iterdir() if d.is_dir()]
        if not inner_dirs:
            continue
        house_dir = inner_dirs[0]  # e.g. 00_enertalk_dataset/00/

        house_id = f"ENERTALK_House_{house_num_str}"
        print(f"\n  --- {house_id} ---")

        for canonical in ["FRIDGE", "WASHING_MACHINE"]:
            print(f"  Processing {canonical}...")
            raw = load_house_appliance(house_dir, canonical)
            if raw is None or len(raw) == 0:
                print(f"    No data found for {canonical}")
                continue

            print(f"    Raw rows: {len(raw):,}  ({raw['timestamp'].min().date()} → {raw['timestamp'].max().date()})")

            try:
                hourly = compute_hourly(raw, KR_THRESHOLD[canonical], sample_sec=15,
                                       unit_divisor=KR_UNIT_DIVISOR.get(canonical, 3_600_000_000))
            except Exception as e:
                print(f"    ERROR hourly: {e}")
                continue

            try:
                monthly = engineer_monthly(hourly, canonical, house_id, synth_model)
            except Exception as e:
                print(f"    ERROR monthly: {e}")
                continue

            if monthly.empty or len(monthly) < MIN_MONTHS:
                print(f"    SKIP: only {len(monthly)} months (min {MIN_MONTHS})")
                continue

            print(f"    → {len(monthly)} months")
            appliance_data[canonical].append(monthly)

    print(f"\n[3/3] Combining and saving...")
    for canonical, frames in appliance_data.items():
        if not frames:
            print(f"  No data for {canonical}")
            continue

        df = pd.concat(frames, ignore_index=True)

        # Ghost appliance filter
        house_avg  = df.groupby("house_id")["kwh_total"].mean()
        valid_h    = house_avg[house_avg >= MIN_AVG_KWH].index
        removed    = set(df["house_id"].unique()) - set(valid_h)
        if removed:
            print(f"  Removed ghost houses for {canonical}: {sorted(removed)}")
        df = df[df["house_id"].isin(valid_h)].copy()

        # Compute house_usage_intensity within ENERTALK
        global_avg = df["kwh_total"].mean()
        house_int  = df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6)
        df["house_usage_intensity"] = df["house_id"].map(house_int)

        out_path = OUTPUT_DIR / f"combined_{canonical}_enertalk.csv"
        df.to_csv(out_path, index=False)
        print(f"  {canonical:<20} → {out_path.name}  ({df['house_id'].nunique()} houses, {len(df)} months)")

    print(f"\n  All files saved to: {OUTPUT_DIR.resolve()}")
    print(f"\n{'='*70}\n  ENERTALK PREPROCESSING COMPLETE\n{'='*70}\n")

if __name__ == "__main__":
    run_enertalk_preprocessing()
