"""
=============================================================================
  DEDDIAG PREPROCESSING PIPELINE
  --------------------------------
  Reads DEDDIAG smart home data (Germany, 2017-20) and produces
  combined CSVs compatible with the Plegma model.

  FORMAT:
    Structure : DEDDIAG_Dataset/house_NN/house_NN/
                  items.tsv          → item_id → label mapping
                  item_XXXX_data.tsv.gz → item_id | time | value(watts)
    Sampling  : ~1 second

  APPLIANCE MAPPING:
    Refrigerator   → FRIDGE
    Washing Machine → WASHING_MACHINE
    Skip: Dish Washer, others

  OUTPUT → deddiag_preprocessed/
               combined_FRIDGE_deddiag.csv
               combined_WASHING_MACHINE_deddiag.csv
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

DEDDIAG_ROOT = Path(r"W:\PROJECTS\GRAD PROJECT\ORIGINAL_DATASETS\DEDDIAG_DATASET\DEDDIAG_Dataset")
PLEGMA_DIR   = Path(r"W:\PROJECTS\GRAD PROJECT\ORIGINAL_DATASETS\PLEGMADATASET_CLEAN")  # Not used for temp model
OUTPUT_DIR   = Path("deddiag_preprocessed")

MIN_MONTH_COVERAGE = 0.5
MIN_AVG_KWH        = 0.1
MIN_MONTHS         = 3
ACTIVE_MIN_THRESH  = 1.0
BASE_TEMP          = 18.0

CANONICAL_MAP = {
    "refrigerator":   "FRIDGE",
    "washing machine": "WASHING_MACHINE",
}

DE_WATTAGE   = {"FRIDGE": 150, "WASHING_MACHINE": 2000}
DE_THRESHOLD = {"FRIDGE": 10,  "WASHING_MACHINE": 50}

SEASONS = {12:0, 1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:3, 10:3, 11:3}

# Karlsruhe, Germany monthly climate averages
KARLSRUHE_CLIMATE = {
    1:  {"mean": 2.0,  "max": 5.0,  "min": -1.0, "humidity": 83},
    2:  {"mean": 3.5,  "max": 7.5,  "min": -0.5, "humidity": 78},
    3:  {"mean": 7.5,  "max": 12.5, "min": 2.5,  "humidity": 72},
    4:  {"mean": 12.0, "max": 17.5, "min": 6.5,  "humidity": 66},
    5:  {"mean": 16.5, "max": 22.0, "min": 11.0, "humidity": 67},
    6:  {"mean": 20.0, "max": 25.5, "min": 14.5, "humidity": 66},
    7:  {"mean": 22.0, "max": 27.5, "min": 16.5, "humidity": 66},
    8:  {"mean": 21.5, "max": 27.0, "min": 16.0, "humidity": 67},
    9:  {"mean": 17.0, "max": 22.5, "min": 11.5, "humidity": 73},
    10: {"mean": 11.5, "max": 16.0, "min": 7.0,  "humidity": 79},
    11: {"mean": 6.0,  "max": 9.5,  "min": 2.5,  "humidity": 84},
    12: {"mean": 2.5,  "max": 5.5,  "min": -0.5, "humidity": 84},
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
    ext = KARLSRUHE_CLIMATE[month]["mean"]
    return ext + 4.0  # Standard indoor/outdoor offset for temperate climates


# =============================================================================
#  READ ITEMS.TSV → APPLIANCE MAP
# =============================================================================

def read_items(house_inner: Path) -> dict:
    """Return {item_id (int): canonical_name} for target appliances."""
    items_path = house_inner / "items.tsv"
    if not items_path.exists():
        return {}
    df = pd.read_csv(items_path, sep="\t")
    # Columns: item_id, label, category, house
    result = {}
    for _, row in df.iterrows():
        label = str(row.get("label", "")).strip().lower()
        canon = CANONICAL_MAP.get(label)
        if canon:
            result[int(row["item_id"])] = canon
    return result

# =============================================================================
#  LOAD ITEM DATA FILE
# =============================================================================

def load_item_data(house_inner: Path, item_id: int) -> pd.DataFrame | None:
    """Load item_XXXX_data.tsv.gz → DataFrame with timestamp, value(W)."""
    path = house_inner / f"item_{item_id:04d}_data.tsv.gz"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, sep="\t", compression="gzip")
        # Columns: item_id, time, value
        df["time"]  = pd.to_datetime(df["time"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0).clip(lower=0)
        df = df.dropna(subset=["time"]).sort_values("time")
        return df[["time", "value"]].rename(columns={"time": "timestamp", "value": "active_power"})
    except Exception as e:
        print(f"    ERROR loading item {item_id}: {e}")
        return None

# =============================================================================
#  COMPUTE HOURLY KWH + ACTIVE MINUTES
# =============================================================================

def compute_hourly(raw: pd.DataFrame, threshold_w: float) -> pd.DataFrame:
    work = raw.set_index("timestamp")
    # Detect sampling interval
    diffs = work.index.to_series().diff().dt.total_seconds().dropna()
    sample_sec = max(1, int(diffs.median()))

    kwh_h    = (work["active_power"] * sample_sec / 3_600_000).resample("h").sum()
    active_h = (work["active_power"] > threshold_w).resample("h").sum() * (sample_sec / 60)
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

        clim           = KARLSRUHE_CLIMATE[month_num]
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
            "rated_wattage"              : DE_WATTAGE.get(canonical, np.nan),
            "threshold_w"                : DE_THRESHOLD.get(canonical, np.nan),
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

def run_deddiag_preprocessing():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  DEDDIAG PREPROCESSING PIPELINE")
    print(f"  Root: {DEDDIAG_ROOT}")
    print(f"{'='*70}")

    print(f"\n[1/3] Building synthetic temperature model from Plegma...")
    synth_model = None  # Internal temp computed from climate data directly

    print(f"\n[2/3] Processing DEDDIAG houses...")
    appliance_data = {"FRIDGE": [], "WASHING_MACHINE": []}

    for house_dir in sorted(DEDDIAG_ROOT.iterdir()):
        if not house_dir.is_dir() or not house_dir.name.startswith("house_"):
            continue
        house_num   = house_dir.name  # e.g. house_01
        house_inner = house_dir / house_num
        if not house_inner.exists():
            print(f"  [SKIP] {house_num}: inner dir not found")
            continue

        house_id = f"DEDDIAG_{house_num}"
        print(f"\n  --- {house_id} ---")

        # Read appliance mapping
        item_map = read_items(house_inner)
        if not item_map:
            print(f"  No target appliances found")
            continue

        print(f"  Appliances: {item_map}")

        # Group items by canonical
        canonical_items = {}
        for item_id, canonical in item_map.items():
            canonical_items.setdefault(canonical, []).append(item_id)

        for canonical, item_ids in canonical_items.items():
            print(f"  Processing {canonical} (items: {item_ids})...")
            all_raw = []
            for item_id in item_ids:
                raw = load_item_data(house_inner, item_id)
                if raw is not None:
                    all_raw.append(raw)

            if not all_raw:
                print(f"    No data files found")
                continue

            # If multiple items for same canonical (e.g. 2 fridges), sum them
            if len(all_raw) == 1:
                raw_combined = all_raw[0]
            else:
                # Resample to 1s buckets and sum
                resampled = []
                for df in all_raw:
                    df2 = df.set_index("timestamp")["active_power"].resample("1s").mean().fillna(0)
                    resampled.append(df2)
                summed = resampled[0]
                for r in resampled[1:]:
                    summed = summed.add(r, fill_value=0)
                raw_combined = summed.reset_index()
                raw_combined.columns = ["timestamp", "active_power"]

            print(f"    Raw rows: {len(raw_combined):,}  ({raw_combined['timestamp'].min().date()} → {raw_combined['timestamp'].max().date()})")

            try:
                hourly = compute_hourly(raw_combined, DE_THRESHOLD[canonical])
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

        # Compute house_usage_intensity within DEDDIAG
        global_avg = df["kwh_total"].mean()
        house_int  = df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6)
        df["house_usage_intensity"] = df["house_id"].map(house_int)

        out_path = OUTPUT_DIR / f"combined_{canonical}_deddiag.csv"
        df.to_csv(out_path, index=False)
        print(f"  {canonical:<20} → {out_path.name}  ({df['house_id'].nunique()} houses, {len(df)} months)")

    print(f"\n  All files saved to: {OUTPUT_DIR.resolve()}")
    print(f"\n{'='*70}\n  DEDDIAG PREPROCESSING COMPLETE\n{'='*70}\n")

if __name__ == "__main__":
    run_deddiag_preprocessing()
