"""
=============================================================================
  UK-DALE PREPROCESSING PIPELINE
  --------------------------------
  Reads UK-DALE smart home data (UK, 2012-17) and produces
  combined CSVs compatible with the Plegma model.

  FORMAT:
    ukdale.h5         → HDF5 file with building1..5/elec/meterN/table
    building1.yaml    → appliance metadata: meters, original_name, type
    Sampling          : 6 seconds

  APPLIANCE MAPPING (from building YAML original_name):
    fridge, fridge freezer → FRIDGE
    washing_machine        → WASHING_MACHINE
    boiler                 → WATER_HEATER

  OUTPUT → ukdale_preprocessed/
               combined_FRIDGE_ukdale.csv
               combined_WASHING_MACHINE_ukdale.csv
               combined_WATER_HEATER_ukdale.csv
=============================================================================
"""

import warnings
import numpy as np
import pandas as pd
import yaml
import h5py
from pathlib import Path
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

UKDALE_H5 = Path(r"C:\Users\iMohamed\Desktop\ukdale.h5")
METADATA_DIR = Path(r"W:\PROJECTS\GRAD PROJECT\ORIGINAL_DATASETS\UKDALE_DATASET\ukdale-metadata")
PLEGMA_DIR   = Path(r"W:\PROJECTS\GRAD PROJECT\ORIGINAL_DATASETS\PLEGMADATASET_CLEAN")  # Not used for temp model
OUTPUT_DIR   = Path("ukdale_preprocessed")

MIN_MONTH_COVERAGE = 0.5
MIN_AVG_KWH        = 0.1
MIN_MONTHS         = 3
ACTIVE_MIN_THRESH  = 1.0
BASE_TEMP          = 18.0
SAMPLE_SEC         = 6

# Canonical mapping from YAML original_name values
CANONICAL_MAP = {
    "fridge":           "FRIDGE",
    "fridge freezer":   "FRIDGE",
    "washing_machine":  "WASHING_MACHINE",
    "washer dryer":     "WASHING_MACHINE",
    "boiler":           "WATER_HEATER",
}

UK_WATTAGE   = {"FRIDGE": 150, "WASHING_MACHINE": 2000, "WATER_HEATER": 3000}
UK_THRESHOLD = {"FRIDGE": 10,  "WASHING_MACHINE": 50,   "WATER_HEATER": 100}

SEASONS = {12:0, 1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:3, 10:3, 11:3}

# London, UK monthly climate averages
LONDON_CLIMATE = {
    1:  {"mean": 5.2,  "max": 8.1,  "min": 2.4,  "humidity": 80},
    2:  {"mean": 5.3,  "max": 8.6,  "min": 2.1,  "humidity": 76},
    3:  {"mean": 7.5,  "max": 11.5, "min": 3.6,  "humidity": 71},
    4:  {"mean": 10.1, "max": 14.9, "min": 5.3,  "humidity": 65},
    5:  {"mean": 13.5, "max": 18.5, "min": 8.5,  "humidity": 65},
    6:  {"mean": 16.5, "max": 21.8, "min": 11.2, "humidity": 64},
    7:  {"mean": 18.7, "max": 24.1, "min": 13.3, "humidity": 64},
    8:  {"mean": 18.6, "max": 23.8, "min": 13.4, "humidity": 66},
    9:  {"mean": 15.7, "max": 20.4, "min": 11.0, "humidity": 72},
    10: {"mean": 11.8, "max": 15.8, "min": 7.9,  "humidity": 78},
    11: {"mean": 8.0,  "max": 11.0, "min": 5.0,  "humidity": 82},
    12: {"mean": 5.6,  "max": 8.2,  "min": 3.0,  "humidity": 82},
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
    ext = LONDON_CLIMATE[month]["mean"]
    return ext + 3.0  # Standard indoor/outdoor offset for temperate climates


# =============================================================================
#  PARSE YAML → METER MAPPING
# =============================================================================

def parse_yaml_appliances(building_num: int) -> dict:
    """
    Returns {meter_num (int): canonical_name} for target appliances.
    Only the LAST active dates_active entry matters; if dates_active exists
    with no end date, the appliance is currently active.
    """
    yaml_path = METADATA_DIR / f"building{building_num}.yaml"
    if not yaml_path.exists():
        return {}

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    appliances = data.get("appliances", [])
    result = {}

    for app in appliances:
        original_name = str(app.get("original_name", "")).lower().strip()
        app_type      = str(app.get("type", "")).lower().strip()

        # Try original_name first, then type
        canon = CANONICAL_MAP.get(original_name) or CANONICAL_MAP.get(app_type)
        if not canon:
            continue

        meters = app.get("meters", [])
        if not meters:
            continue

        meter_num = meters[0]  # primary meter
        if meter_num == 0:
            continue  # meter 0 = not monitored

        result[meter_num] = canon

    return result

# =============================================================================
#  READ METER FROM HDF5
# =============================================================================



# =============================================================================
#  COMPUTE HOURLY KWH + ACTIVE MINUTES
# =============================================================================

def compute_hourly(raw: pd.DataFrame, threshold_w: float) -> pd.DataFrame:
    work = raw.set_index("timestamp")
    kwh_h    = (work["active_power"] * SAMPLE_SEC / 3_600_000).resample("h").sum()
    active_h = (work["active_power"] > threshold_w).resample("h").sum() * (SAMPLE_SEC / 60)
    result   = pd.DataFrame({"kwh": kwh_h, "active_min": active_h})
    result.index.name = "timestamp"
    return result.reset_index()

# =============================================================================
#  HELPER FEATURES
# =============================================================================

def compute_ac_session_features(month_data, min_gap_hours=3):
    is_on = (month_data["active_min"] > 0).astype(int).values
    if is_on.sum() == 0:
        return {"avg_hours_between_sessions": np.nan, "avg_session_length_hours": np.nan, "n_ac_sessions": 0}
    sessions, in_session, session_start, off_count = [], False, 0, 0
    for i, val in enumerate(is_on):
        if val == 1:
            if not in_session: session_start, in_session = i, True
            off_count = 0
        else:
            if in_session:
                off_count += 1
                if off_count >= min_gap_hours:
                    sessions.append((session_start, i - min_gap_hours))
                    in_session, off_count = False, 0
    if in_session: sessions.append((session_start, len(is_on) - 1))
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

    all_months  = sorted(hourly["yearmonth"].unique())
    monthly_kwh = hourly.groupby("yearmonth")["kwh"].sum()
    rows = []

    for idx, ym in enumerate(all_months):
        mask       = hourly["yearmonth"] == ym
        month_data = hourly[mask]
        if len(month_data) == 0: continue

        expected_hours = pd.Period(ym, freq="M").days_in_month * 24
        coverage       = len(month_data) / expected_hours
        if coverage < MIN_MONTH_COVERAGE: continue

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

        clim           = LONDON_CLIMATE[month_num]
        ext_temp_mean  = clim["mean"]
        int_temp_mean  = estimate_int_temp(month_num, synth_model)
        ext_hum_mean   = float(clim["humidity"])
        cdd = max(0.0, (ext_temp_mean - BASE_TEMP) * pd.Period(ym,freq="M").days_in_month)
        hdd = max(0.0, (BASE_TEMP - ext_temp_mean) * pd.Period(ym,freq="M").days_in_month)

        on_hours       = month_data[month_data["is_on"] == 1]
        n_active_days  = int(month_data.groupby("date")["is_on"].max().sum())
        n_off_days_m   = pd.Period(ym,freq="M").days_in_month - n_active_days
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

        month_start = ym.to_timestamp()
        days_since  = compute_days_since_last_use(daily, month_start)
        ac_feats    = compute_ac_session_features(month_data)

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
            "coverage_pct"               : round(coverage*100,1),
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
            "int_hum_mean"               : 60.0,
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
            "rated_wattage"              : UK_WATTAGE.get(canonical, np.nan),
            "threshold_w"                : UK_THRESHOLD.get(canonical, np.nan),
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

def read_meter(h5_path: Path, building_num: int, meter_num: int) -> pd.DataFrame | None:
    """Read one meter using pandas read_hdf (PyTables backend).
    UK-DALE HDF5 structure: /buildingN/elec/meterN/table
    columns: index (unix ns), values_block_0 (float32 power)
    """
    key = f"/building{building_num}/elec/meter{meter_num}/table"
    try:
        df = pd.read_hdf(str(h5_path), key=key)
        if "index" not in df.columns or "values_block_0" not in df.columns:
            print(f"    Unexpected columns: {df.columns.tolist()}")
            return None
        timestamps = pd.to_datetime(df["index"].astype("int64"), unit="ns", errors="coerce")
        power = df["values_block_0"].astype(float).clip(lower=0)
        out = pd.DataFrame({"timestamp": timestamps, "active_power": power})
        out = out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        return out
    except Exception as e:
        print(f"    ERROR reading meter {meter_num}: {e}")
        return None


def run_ukdale_preprocessing():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  UK-DALE PREPROCESSING PIPELINE")
    print(f"  HDF5: {UKDALE_H5}")
    print(f"{'='*70}")

    print(f"\n[1/3] Building synthetic temperature model from Plegma...")
    synth_model = None  # Internal temp computed from climate data directly

    print(f"\n[2/3] Processing UK-DALE buildings...")
    appliance_data = {"FRIDGE": [], "WASHING_MACHINE": [], "WATER_HEATER": []}

    with h5py.File(str(UKDALE_H5), "r") as f:
        buildings = [k for k in f.keys() if k.startswith("building")]
    print(f"  Buildings found: {buildings}")

    for building_key in sorted(buildings):
        building_num = int(building_key.replace("building", ""))
        house_id     = f"UKDALE_Building{building_num}"
        print(f"\n  --- {house_id} ---")

        # Parse YAML for appliance → meter mapping
        meter_map = parse_yaml_appliances(building_num)
        if not meter_map:
            print(f"  No target appliances in YAML")
            continue

        print(f"  Meter map: {meter_map}")

        # Group meters by canonical (in case multiple meters map to same appliance)
        canonical_meters = {}
        for meter, canon in meter_map.items():
            canonical_meters.setdefault(canon, []).append(meter)

        for canonical, meters in canonical_meters.items():
            print(f"  Processing {canonical} (meters: {meters})...")
            all_raw = []
            for meter_num in meters:
                raw = read_meter(UKDALE_H5, building_num, meter_num)
                if raw is not None and len(raw) > 0:
                    all_raw.append(raw)

            if not all_raw:
                print(f"    No data found")
                continue

            # Sum if multiple meters
            if len(all_raw) == 1:
                raw_combined = all_raw[0]
            else:
                resampled = []
                for df in all_raw:
                    df2 = df.set_index("timestamp")["active_power"].resample("6s").mean().fillna(0)
                    resampled.append(df2)
                summed = resampled[0]
                for r in resampled[1:]:
                    summed = summed.add(r, fill_value=0)
                raw_combined = summed.reset_index()
                raw_combined.columns = ["timestamp", "active_power"]

            print(f"    Raw rows: {len(raw_combined):,}  ({raw_combined['timestamp'].min().date()} → {raw_combined['timestamp'].max().date()})")

            try:
                hourly = compute_hourly(raw_combined, UK_THRESHOLD[canonical])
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

        # Compute house_usage_intensity within UK-DALE
        global_avg = df["kwh_total"].mean()
        house_int  = df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6)
        df["house_usage_intensity"] = df["house_id"].map(house_int)

        out_path = OUTPUT_DIR / f"combined_{canonical}_ukdale.csv"
        df.to_csv(out_path, index=False)
        print(f"  {canonical:<20} → {out_path.name}  ({df['house_id'].nunique()} houses, {len(df)} months)")

    print(f"\n  All files saved to: {OUTPUT_DIR.resolve()}")
    print(f"\n{'='*70}\n  UK-DALE PREPROCESSING COMPLETE\n{'='*70}\n")

if __name__ == "__main__":
    run_ukdale_preprocessing()