"""
=============================================================================
  PLEGMA PREPROCESSING PIPELINE
  ------------------------------
  Reads raw per-house data and produces one combined CSV per appliance type.

  OUTPUT  →  preprocessed_data/
               combined_ac_1.csv
               combined_ac_2.csv
               combined_boiler.csv
               combined_fridge.csv
               combined_washing_machine.csv
               combined_dishwasher.csv   (if present)
               combined_<other>.csv      (any other detected appliance)

  Each CSV has one row per house × month with all features needed for training.

  CONFIGURE ONLY DATA_ROOT BELOW — everything else is automatic.
=============================================================================
"""

import warnings
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

DATA_ROOT  = Path(r"W:\PROJECTS\GRAD PROJECT\ORIGINAL_DATASETS\PLEGMADATASET_CLEAN\Clean_Dataset")
OUTPUT_DIR = Path(r"W:\Projects\Grad Project\preprocessed_data")

# Columns that are never appliance power readings
NON_APPLIANCE_COLS = {"timestamp", "v", "a", "p_agg", "issues"}

# Canonical appliance name mapping — merges variants into one name
CANONICAL_NAMES = {
    "ac_1"            : "AC",
    "ac_2"            : "AC",
    "ac_3"            : "AC",
    "fridge"          : "FRIDGE",
    "fridge_1"        : "FRIDGE",
    "fridge_2"        : "FRIDGE",
    "boiler"          : "WATER_HEATER",
    "washing_machine" : "WASHING_MACHINE",
}

# Appliances to skip entirely
SKIP_APPLIANCES = {"dishwasher", "kettle"}


# Seasons
SEASONS = {12:0, 1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:3, 10:3, 11:3}
SEASON_NAMES = {0:"Winter", 1:"Spring", 2:"Summer", 3:"Autumn"}

# Heating/Cooling base temperature (degrees C)
BASE_TEMP = 18.0

# Minimum coverage to include a month in training (fraction)
MIN_MONTH_COVERAGE = 0.5

# Internal temperature missing threshold — above this, use synthetic
SYNTH_TEMP_THRESHOLD = 0.30

# =============================================================================
#  STEP 1 — HOUSE DISCOVERY
# =============================================================================

def discover_houses(root: Path) -> list:
    houses = []
    for i in range(1, 14):
        d = root / f"House_{i:02d}"
        if d.exists():
            houses.append(d)
    return houses

# =============================================================================
#  STEP 2 — LOAD APPLIANCE METADATA
# =============================================================================

def load_appliance_metadata(house_dir: Path) -> dict:
    """
    Returns {col_name: {wattage, threshold, min_on, min_off}}
    from appliances_metadata.csv inside Electric_data/.
    """
    meta_path = house_dir / "Electric_data" / "appliances_metadata.csv"
    if not meta_path.exists():
        return {}
    try:
        df = pd.read_csv(meta_path)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        # Detect appliance name column
        name_col = next((c for c in df.columns if "appliance" in c or "name" in c), df.columns[0])
        result = {}
        for _, row in df.iterrows():
            app_name = str(row[name_col]).strip().lower()
            result[app_name] = {
                "wattage"  : float(row.get("wattage_[w]", row.get("wattage", 0)) or 0),
                "threshold": float(row.get("threshold_[w]", row.get("threshold", 0)) or 0),
                "min_on"   : float(row.get("min_on_(sec)", row.get("min_on", 0)) or 0),
                "min_off"  : float(row.get("min_off_(sec)", row.get("min_off", 0)) or 0),
            }
        return result
    except Exception as e:
        print(f"  [WARN] Could not read appliance metadata: {e}")
        return {}

# =============================================================================
#  STEP 3 — LOAD SOCIODEMOGRAPHIC DATA
# =============================================================================

def load_sociodemographic(house_dir: Path) -> dict:
    """
    Reads the XLSX inside Sociodemographic_Building_Characteristics_Appliances_Usage/
    and extracts all useful features as a flat dict.
    """
    socio_dir = house_dir / "Sociodemographic_Building_Characteristics_Appliances_Usage"
    if not socio_dir.exists():
        return {}

    xlsx_files = list(socio_dir.glob("*.xlsx"))
    if not xlsx_files:
        return {}

    try:
        xl = pd.read_excel(xlsx_files[0], sheet_name=0, header=None)
        data = xl.fillna("").astype(str)

        def find_marked_col(df, row_keyword, marker="x"):
            """Find the column index where marker appears in rows matching keyword."""
            for i, row in df.iterrows():
                for j, cell in enumerate(row):
                    if row_keyword.lower() in cell.lower():
                        # Look for X marker in same or adjacent rows
                        for k in range(i, min(i+3, len(df))):
                            for m, val in enumerate(df.iloc[k]):
                                if str(val).strip().lower() == marker:
                                    return m, k
            return None, None

        def find_value_after(df, keyword):
            """Find numeric/text value in the cell to the right of keyword."""
            for i, row in df.iterrows():
                for j, cell in enumerate(row):
                    if keyword.lower() in str(cell).lower():
                        # Check next cells in same row
                        for m in range(j+1, min(j+5, len(row))):
                            val = str(df.iloc[i, m]).strip()
                            if val and val.lower() not in ["", "nan", "none"]:
                                return val
            return None

        def count_x_in_row(df, keyword):
            """Count X marks in rows near a keyword."""
            for i, row in df.iterrows():
                for j, cell in enumerate(row):
                    if keyword.lower() in str(cell).lower():
                        count = 0
                        for k in range(i, min(i+4, len(df))):
                            for val in df.iloc[k]:
                                if str(val).strip().lower() == "x":
                                    count += 1
                        return count
            return 0

        feats = {}

        # Gender
        for i, row in data.iterrows():
            for j, cell in enumerate(row):
                if "gender" in cell.lower():
                    for k in range(i+1, min(i+6, len(data))):
                        for m, val in enumerate(data.iloc[k]):
                            if str(val).strip().lower() == "x":
                                gender_val = str(data.iloc[k, 0]).strip()
                                feats["gender"] = 0 if "male" in gender_val.lower() and "non" not in gender_val.lower() else (1 if "female" in gender_val.lower() else 2)
                    break

        # Age
        age_val = find_value_after(data, "Age of the respondent")
        try:
            feats["age"] = int(float(age_val)) if age_val else -1
        except:
            feats["age"] = -1

        # Occupants
        feats["n_children"]  = 0
        feats["n_teenagers"] = 0
        feats["n_adults"]    = 0
        feats["n_elderly"]   = 0

        occupant_keywords = {
            "children" : "n_children",
            "teenager" : "n_teenagers",
            "adult"    : "n_adults",
            "65 years" : "n_elderly",
        }
        for i, row in data.iterrows():
            for kw, feat_name in occupant_keywords.items():
                for j, cell in enumerate(row):
                    if kw.lower() in str(cell).lower():
                        # Find X in this row and map to column headers
                        header_row = i - 1
                        if header_row >= 0:
                            headers = data.iloc[header_row]
                            for m, val in enumerate(row):
                                if str(val).strip().lower() == "x" and m < len(headers):
                                    try:
                                        h = str(headers[m]).strip()
                                        if h.isdigit():
                                            feats[feat_name] = int(h)
                                        elif h == "> 5":
                                            feats[feat_name] = 6
                                    except:
                                        pass

        # House type
        house_type_map = {"detached": 0, "semi-detached": 1, "terraced": 2, "apartment": 3}
        feats["house_type"] = -1
        for i, row in data.iterrows():
            for j, cell in enumerate(row):
                if str(cell).strip().lower() == "x":
                    # Check nearby cells for house type
                    for kw, val in house_type_map.items():
                        if j > 0 and kw in str(data.iloc[i, 0]).lower():
                            feats["house_type"] = val

        # Rooms
        rooms_map = {"one room":1, "two rooms":2, "three rooms":3, "four rooms":4, "five rooms":5, "more than five":6}
        feats["n_rooms"] = -1
        for i, row in data.iterrows():
            for j, cell in enumerate(row):
                if str(cell).strip().lower() == "x":
                    for kw, val in rooms_map.items():
                        if kw in str(data.iloc[i, 0]).lower():
                            feats["n_rooms"] = val

        # Heating system
        heating_map = {"radiator (gas)":0, "radiator (oil)":1, "electric storage":2,
                       "electric heater":3, "heat pump":4, "underfloor":5,
                       "air-conditioner":6, "district":7}
        feats["heating_system"] = -1
        for i, row in data.iterrows():
            for j, cell in enumerate(row):
                if str(cell).strip().lower() == "x":
                    for kw, val in heating_map.items():
                        if kw in str(data.iloc[i, 0]).lower():
                            feats["heating_system"] = val

        # Water heater type
        wh_map = {"gas boiler":0, "electric boiler":1, "solar boiler":2,
                  "central heating":3, "buffer tank":4, "immersion":5, "electric shower":6}
        feats["water_heater_type"] = -1
        for i, row in data.iterrows():
            for j, cell in enumerate(row):
                if str(cell).strip().lower() == "x":
                    for kw, val in wh_map.items():
                        if kw in str(data.iloc[i, 0]).lower():
                            feats["water_heater_type"] = val

        # Solar panels
        feats["has_solar"] = -1
        for i, row in data.iterrows():
            for j, cell in enumerate(row):
                if "solar panels" in str(cell).lower():
                    for k in range(i+1, min(i+4, len(data))):
                        for m, val in enumerate(data.iloc[k]):
                            if str(val).strip().lower() == "x":
                                label = str(data.iloc[k, 0]).strip().lower()
                                feats["has_solar"] = 1 if label == "yes" else 0

        # Appliance frequency (for known appliances)
        freq_map = {">5 times/ week": 5, "2-4 times/ week": 3, "weekly": 1, "1-3 times/month": 0.5}
        appliance_freq = {}
        in_freq_section = False
        freq_headers = []
        for i, row in data.iterrows():
            row_vals = [str(v).strip() for v in row]
            if "how often" in " ".join(row_vals).lower():
                in_freq_section = True
                # Next row has headers
                if i+1 < len(data):
                    freq_headers = [str(v).strip() for v in data.iloc[i+1]]
                continue
            if in_freq_section and any(row_vals):
                app_name = str(data.iloc[i, 0]).strip().lower()
                if not app_name or app_name == "nan":
                    in_freq_section = False
                    continue
                for m, val in enumerate(row):
                    if str(val).strip().lower() == "x" and m < len(freq_headers):
                        hdr = freq_headers[m]
                        for fk, fv in freq_map.items():
                            if fk.lower() in hdr.lower():
                                appliance_freq[app_name] = fv
                                break

        # Map appliance frequencies to known column names
        app_name_map = {
            "washing machine": "washing_machine",
            "washer/dryer": "washing_machine",
            "dishwasher": "dishwasher",
            "fridge-freezer": "fridge",
            "standalone fridge": "fridge",
            "ac": "ac_1",
            "kettle": "kettle",
        }
        for raw_name, col_name in app_name_map.items():
            for k, v in appliance_freq.items():
                if raw_name in k:
                    feats[f"freq_{col_name}"] = v

        # Usage days (weekday/weekend per appliance)
        weekday_cols = ["monday","tuesday","wednesday","thursday","friday"]
        weekend_cols = ["saturday","sunday"]
        in_days_section = False
        days_headers = []
        for i, row in data.iterrows():
            row_vals = [str(v).strip() for v in row]
            if "which days" in " ".join(row_vals).lower():
                in_days_section = True
                if i+1 < len(data):
                    days_headers = [str(v).strip().lower() for v in data.iloc[i+1]]
                continue
            if in_days_section:
                app_name = str(data.iloc[i, 0]).strip().lower()
                if not app_name or app_name == "nan":
                    in_days_section = False
                    continue
                weekday_use = False
                weekend_use = False
                for m, val in enumerate(row):
                    if str(val).strip().lower() == "x" and m < len(days_headers):
                        h = days_headers[m]
                        if any(d in h for d in weekday_cols):
                            weekday_use = True
                        if any(d in h for d in weekend_cols):
                            weekend_use = True
                for raw_name, col_name in app_name_map.items():
                    if raw_name in app_name:
                        feats[f"weekday_use_{col_name}"] = int(weekday_use)
                        feats[f"weekend_use_{col_name}"] = int(weekend_use)

        return feats

    except Exception as e:
        print(f"  [WARN] Could not parse sociodemographic data: {e}")
        return {}

# =============================================================================
#  STEP 4 — LOAD RAW ELECTRIC DATA
# =============================================================================

def load_electric_raw(house_dir: Path) -> pd.DataFrame | None:
    elec_dir = house_dir / "Electric_data"
    if not elec_dir.exists():
        return None
    files = sorted(elec_dir.glob("????-??.csv"))
    if not files:
        return None
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, low_memory=False))
        except Exception as e:
            print(f"  [WARN] Could not read {f.name}: {e}")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    ts_col = next((c for c in df.columns if "time" in c.lower()), None)
    if ts_col is None:
        return None
    df[ts_col] = pd.to_datetime(df[ts_col], dayfirst=True, errors="coerce")
    df = df.rename(columns={ts_col: "timestamp"})
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    return df

# =============================================================================
#  STEP 5 — LOAD ENVIRONMENTAL DATA
# =============================================================================

def load_environmental(house_dir: Path) -> pd.DataFrame | None:
    env_dir = house_dir / "Environmental_data"
    if not env_dir.exists():
        return None
    files = sorted(env_dir.glob("????-??.csv"))
    if not files:
        return None
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, low_memory=False))
        except Exception as e:
            print(f"  [WARN] Could not read env {f.name}: {e}")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    ts_col = next((c for c in df.columns if "time" in c.lower()), None)
    if ts_col is None:
        return None
    df[ts_col] = pd.to_datetime(df[ts_col], dayfirst=True, errors="coerce")
    df = df.rename(columns={ts_col: "timestamp"})
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    for col in ["internal_temperature","internal_humidity",
                "external_temperature","external_humidity"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

# =============================================================================
#  STEP 6 — COMPUTE HOURLY KWH AND ACTIVE MINUTES PER APPLIANCE
# =============================================================================

def compute_hourly_appliance(raw: pd.DataFrame,
                              app_col: str,
                              threshold_w: float) -> pd.DataFrame:
    """
    From 10-second raw wattage readings compute per-hour:
      - active_min  : minutes the device was ON (power > threshold)
      - kwh         : actual energy consumed using raw watt readings
    """
    df = raw[["timestamp", app_col]].copy()
    df[app_col] = pd.to_numeric(df[app_col], errors="coerce").fillna(0)
    df = df.set_index("timestamp")

    # kWh: sum(watts * 10s) / 3,600,000
    kwh_hourly = (df[app_col] * 10 / 3_600_000).resample("h").sum()

    # Active minutes: count of 10s windows above threshold × (10/60)
    active_hourly = (df[app_col] > threshold_w).resample("h").sum() * (10 / 60)

    result = pd.DataFrame({
        "kwh"       : kwh_hourly,
        "active_min": active_hourly,
    })
    result.index.name = "timestamp"
    return result.reset_index()

# =============================================================================
#  STEP 7 — HOURLY ENVIRONMENTAL (RESAMPLE 15MIN → HOURLY)
# =============================================================================

def compute_hourly_env(env_df: pd.DataFrame) -> pd.DataFrame:
    env = env_df.copy().set_index("timestamp")
    for col in env.columns:
        env[col] = pd.to_numeric(env[col], errors="coerce")
    hourly = env.resample("h").mean()
    hourly.index.name = "timestamp"
    return hourly.reset_index()

# =============================================================================
#  STEP 8 — SYNTHETIC INTERNAL TEMPERATURE
# =============================================================================

def build_synth_temp_model(all_hourly_envs: list) -> LinearRegression | None:
    """
    Train a linear regression: internal_temp = f(external_temp, season)
    using only houses with good internal temperature coverage.
    """
    frames = []
    for env_h in all_hourly_envs:
        if env_h is None:
            continue
        if "internal_temperature" not in env_h.columns or \
           "external_temperature" not in env_h.columns:
            continue
        sub = env_h[["timestamp","internal_temperature","external_temperature"]].dropna()
        if sub["internal_temperature"].isna().mean() > SYNTH_TEMP_THRESHOLD:
            continue
        sub = sub.dropna()
        sub["month"] = sub["timestamp"].dt.month
        sub["season"] = sub["month"].map(SEASONS)
        frames.append(sub)

    if not frames:
        return None

    combined = pd.concat(frames, ignore_index=True)
    X = combined[["external_temperature","season"]].values
    y = combined["internal_temperature"].values
    model = LinearRegression()
    model.fit(X, y)
    return model


def fill_synthetic_temp(env_hourly: pd.DataFrame,
                         synth_model: LinearRegression) -> pd.DataFrame:
    env = env_hourly.copy()
    if "internal_temperature" not in env.columns:
        env["internal_temperature"] = np.nan
    if "external_temperature" not in env.columns:
        return env

    missing_mask = env["internal_temperature"].isna()
    if missing_mask.sum() == 0:
        return env

    env["_month"]  = env["timestamp"].dt.month
    env["_season"] = env["_month"].map(SEASONS)

    # Only predict where external_temp is also not NaN
    can_predict = missing_mask & env["external_temperature"].notna() & env["_season"].notna()
    if can_predict.sum() > 0:
        X_miss = env.loc[can_predict, ["external_temperature", "_season"]].values
        env.loc[can_predict, "internal_temperature"] = synth_model.predict(X_miss)

    # Any remaining NaN (external also missing) — fill with known mean or fallback
    still_missing = env["internal_temperature"].isna()
    if still_missing.sum() > 0:
        known_mean = env.loc[~missing_mask, "internal_temperature"].mean()
        if np.isnan(known_mean):
            known_mean = 22.0
        env.loc[still_missing, "internal_temperature"] = known_mean

    env["internal_temperature_synthetic"] = missing_mask.astype(int)
    env = env.drop(columns=["_month", "_season"])
    return env

# =============================================================================
#  STEP 9 — MONTHLY FEATURE ENGINEERING
# =============================================================================


# =============================================================================
#  FEATURE HELPERS — days_since_last_use & AC session features
# =============================================================================

def compute_days_since_last_use(daily: pd.DataFrame,
                                 month_start: pd.Timestamp) -> float:
    """
    WASHING_MACHINE feature:
    Days since the device was last used BEFORE this month started.
    Longer gap → higher probability of heavy usage this month.
    Returns NaN if no prior usage found.
    """
    prior = daily[daily["date"] < month_start]
    if prior.empty:
        return np.nan
    used_days = prior[prior["daily_active_min"] > 1.0]["date"]
    if used_days.empty:
        return np.nan
    last_used = used_days.max()
    return float((month_start - last_used).days)


def compute_ac_session_features(month_data: pd.DataFrame,
                                  min_gap_hours: int = 3) -> dict:
    """
    AC features:
    Detect AC on-sessions using min_gap_hours consecutive off-hours as
    a session boundary.
    Returns:
      avg_hours_between_sessions : avg rest hours between sessions
      avg_session_length_hours   : avg duration of each on-session
      n_sessions                 : number of sessions in the month
    """
    is_on = (month_data["active_min"] > 0).astype(int).values

    if is_on.sum() == 0:
        return {
            "avg_hours_between_sessions": np.nan,
            "avg_session_length_hours"  : np.nan,
            "n_sessions"                : 0,
        }

    sessions  = []
    in_session = False
    session_start = 0
    off_count = 0

    for i, val in enumerate(is_on):
        if val == 1:
            if not in_session:
                session_start = i
                in_session    = True
            off_count = 0
        else:
            if in_session:
                off_count += 1
                if off_count >= min_gap_hours:
                    session_end = i - min_gap_hours
                    sessions.append((session_start, session_end))
                    in_session = False
                    off_count  = 0

    if in_session:
        sessions.append((session_start, len(is_on) - 1))

    if not sessions:
        return {
            "avg_hours_between_sessions": np.nan,
            "avg_session_length_hours"  : np.nan,
            "n_sessions"                : 0,
        }

    session_lengths = [end - start + 1 for start, end in sessions]
    avg_length      = float(np.mean(session_lengths))

    gaps = [sessions[i][0] - sessions[i-1][1] - 1
            for i in range(1, len(sessions))
            if sessions[i][0] - sessions[i-1][1] - 1 > 0]
    avg_gap = float(np.mean(gaps)) if gaps else np.nan

    return {
        "avg_hours_between_sessions": avg_gap,
        "avg_session_length_hours"  : avg_length,
        "n_sessions"                : len(sessions),
    }



def engineer_monthly_features(hourly: pd.DataFrame,
                               env_hourly: pd.DataFrame,
                               app_col: str,
                               house_id: str,
                               app_meta: dict,
                               socio: dict) -> pd.DataFrame:
    """
    Merge hourly appliance + env data and compute one row per month.
    Behavioral features use CURRENT month data (strongest signal).
    """
    merged = pd.merge(hourly, env_hourly, on="timestamp", how="left")
    merged["timestamp"] = pd.to_datetime(merged["timestamp"])
    merged["yearmonth"]  = merged["timestamp"].dt.to_period("M")
    merged["date"]       = merged["timestamp"].dt.date
    merged["hour"]       = merged["timestamp"].dt.hour
    merged["weekday"]    = merged["timestamp"].dt.weekday
    merged["month"]      = merged["timestamp"].dt.month
    merged["season"]     = merged["month"].map(SEASONS)
    merged["is_on"]      = (merged["active_min"] > 0).astype(int)

    daily_agg = {"daily_kwh": ("kwh", "sum"), "daily_active_min": ("active_min", "sum")}
    if "external_temperature" in merged.columns:
        daily_agg["daily_ext_temp"] = ("external_temperature", "mean")
    if "internal_temperature" in merged.columns:
        daily_agg["daily_int_temp"] = ("internal_temperature", "mean")
    daily = merged.groupby("date").agg(**daily_agg).reset_index()
    if "daily_ext_temp" not in daily.columns:
        daily["daily_ext_temp"] = np.nan
    if "daily_int_temp" not in daily.columns:
        daily["daily_int_temp"] = np.nan
    daily["date"]       = pd.to_datetime(daily["date"])
    daily["is_off_day"] = (daily["daily_active_min"] <= 1.0).astype(int)

    rows       = []
    all_months = sorted(merged["yearmonth"].unique())
    monthly_kwh  = merged.groupby("yearmonth")["kwh"].sum()
    monthly_amin = merged.groupby("yearmonth")["active_min"].sum()

    # house_usage_intensity: will be filled after all months known
    # Use mean monthly kwh for this house as proxy (normalized later in combine_all)
    house_mean_kwh = float(monthly_kwh.mean()) if len(monthly_kwh) > 0 else 1.0
    house_usage_intensity = house_mean_kwh  # raw value; combine_all.py normalizes

    for idx, ym in enumerate(all_months):
        mask       = merged["yearmonth"] == ym
        month_data = merged[mask]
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

        def get_lag(n):
            if idx < n:
                return np.nan
            lag_ym = all_months[idx - n]
            return float(monthly_kwh.get(lag_ym, np.nan))

        kwh_lag1 = get_lag(1)
        kwh_lag2 = get_lag(2)
        kwh_lag3 = get_lag(3)

        same_month_ly = next(
            (float(monthly_kwh[m]) for m in all_months
             if m.month == month_num and m.year == ym.year - 1), np.nan)

        lag_vals  = [get_lag(k) for k in range(1, 4) if not np.isnan(get_lag(k))]
        roll_mean = float(np.mean(lag_vals)) if lag_vals else np.nan
        roll_std  = float(np.std(lag_vals))  if len(lag_vals) > 1 else np.nan

        month_dates = pd.date_range(dt, periods=pd.Period(ym, freq="M").days_in_month)
        n_weekdays  = sum(1 for d in month_dates if d.weekday() < 5)
        n_weekends  = sum(1 for d in month_dates if d.weekday() >= 5)
        is_summer   = 1 if season_num == 2 else 0
        is_winter   = 1 if season_num == 0 else 0

        ext_temp = month_data["external_temperature"].dropna() \
                   if "external_temperature" in month_data.columns else pd.Series(dtype=float)
        int_temp = month_data["internal_temperature"].dropna() \
                   if "internal_temperature" in month_data.columns else pd.Series(dtype=float)
        int_hum  = month_data["internal_humidity"].dropna() \
                   if "internal_humidity" in month_data.columns else pd.Series(dtype=float)
        ext_hum  = month_data["external_humidity"].dropna() \
                   if "external_humidity" in month_data.columns else pd.Series(dtype=float)

        ext_temp_mean = float(ext_temp.mean()) if len(ext_temp) else np.nan
        ext_temp_max  = float(ext_temp.max())  if len(ext_temp) else np.nan
        ext_temp_min  = float(ext_temp.min())  if len(ext_temp) else np.nan
        ext_temp_std  = float(ext_temp.std())  if len(ext_temp) > 1 else np.nan
        int_temp_mean = float(int_temp.mean()) if len(int_temp) else np.nan
        int_hum_mean  = float(int_hum.mean())  if len(int_hum) else np.nan
        ext_hum_mean  = float(ext_hum.mean())  if len(ext_hum) else np.nan

        dm  = daily[daily["date"].dt.to_period("M") == ym]
        cdd = float((dm["daily_ext_temp"] - BASE_TEMP).clip(lower=0).sum()) if len(dm) else np.nan
        hdd = float((BASE_TEMP - dm["daily_ext_temp"]).clip(lower=0).sum()) if len(dm) else np.nan

        on_hours      = month_data[month_data["is_on"] == 1]
        n_active_days = int(month_data.groupby("date")["is_on"].max().sum())
        n_off_days_m  = pd.Period(ym, freq="M").days_in_month - n_active_days
        avg_daily_amin = float(on_hours["active_min"].sum() / n_active_days) \
                         if n_active_days > 0 else 0.0

        peak_hour = int(on_hours.groupby("hour")["active_min"].sum().idxmax()) \
                    if len(on_hours) > 0 else -1

        total_amin   = month_data["active_min"].sum()
        weekend_amin = month_data[month_data["weekday"] >= 5]["active_min"].sum()
        weekend_ratio = float(weekend_amin / total_amin) if total_amin > 0 else 0.0

        dm_off = dm["is_off_day"].values if len(dm) else np.array([])
        max_off_streak, cur_streak = 0, 0
        for v in dm_off:
            if v == 1:
                cur_streak += 1
                max_off_streak = max(max_off_streak, cur_streak)
            else:
                cur_streak = 0

        synth_flag = month_data.get("internal_temperature_synthetic",
                                     pd.Series([0]*len(month_data))).mean()
        rated_w   = app_meta.get("wattage", np.nan)
        threshold = app_meta.get("threshold", np.nan)

        row = {
            "house_id"           : house_id,
            "appliance"          : app_col,
            "yearmonth"          : str(ym),
            "month"              : month_num,
            "season"             : season_num,
            "is_summer"          : is_summer,
            "is_winter"          : is_winter,
            "days_in_month"      : pd.Period(ym, freq="M").days_in_month,
            "n_weekdays"         : n_weekdays,
            "n_weekends"         : n_weekends,
            "coverage_pct"       : round(coverage * 100, 1),
            "kwh_total"          : kwh_total,
            "active_min_total"   : amin_total,
            "is_device_off"      : is_device_off,
            "kwh_lag1"           : kwh_lag1,
            "kwh_lag2"           : kwh_lag2,
            "kwh_lag3"           : kwh_lag3,
            "kwh_same_month_ly"  : same_month_ly,
            "kwh_roll3_mean"     : roll_mean,
            "kwh_roll3_std"      : roll_std,
            "ext_temp_mean"      : ext_temp_mean,
            "ext_temp_max"       : ext_temp_max,
            "ext_temp_min"       : ext_temp_min,
            "ext_temp_std"       : ext_temp_std,
            "int_temp_mean"      : int_temp_mean,
            "int_hum_mean"       : int_hum_mean,
            "ext_hum_mean"       : ext_hum_mean,
            "cooling_degree_days": cdd,
            "heating_degree_days": hdd,
            "int_temp_synthetic" : round(float(synth_flag), 2),
            "n_active_days"      : n_active_days,
            "n_off_days"         : n_off_days_m,
            "longest_off_streak" : max_off_streak,
            "avg_daily_amin_on"  : avg_daily_amin,
            "peak_hour"          : peak_hour,
            "weekend_ratio"      : weekend_ratio,
            "house_usage_intensity": house_usage_intensity,
            "rated_wattage"      : rated_w,
            "threshold_w"        : threshold,
        }

        # ── Feature: days_since_last_use (WASHING_MACHINE) ──────────────
        month_start = ym.to_timestamp()
        days_since  = compute_days_since_last_use(daily, month_start)
        row["days_since_last_use"] = days_since

        # ── Features: AC session stats ───────────────────────────────────
        ac_feats = compute_ac_session_features(month_data, min_gap_hours=3)
        row["avg_hours_between_sessions"] = ac_feats["avg_hours_between_sessions"]
        row["avg_session_length_hours"]   = ac_feats["avg_session_length_hours"]
        row["n_ac_sessions"]              = ac_feats["n_sessions"]

        rows.append(row)

    return pd.DataFrame(rows)


def label_vacant_months(all_appliance_dfs: dict) -> dict:
    """
    A month in a house is vacant if ALL appliances show 0 kwh.
    all_appliance_dfs: {app_col: df with house_id, yearmonth, kwh_total}
    Returns same dicts with is_vacant column added.
    """
    # Build a combined view: house × yearmonth → set of (app, kwh)
    records = []
    for app_col, df in all_appliance_dfs.items():
        if df is None or df.empty:
            continue
        for _, row in df.iterrows():
            records.append({
                "house_id" : row["house_id"],
                "yearmonth": row["yearmonth"],
                "app_col"  : app_col,
                "kwh_total": row["kwh_total"],
            })

    if not records:
        return all_appliance_dfs

    combined = pd.DataFrame(records)
    # Group by house × month: if ALL apps have 0 kwh → vacant
    house_month_any = combined.groupby(["house_id","yearmonth"])["kwh_total"].sum()
    vacant_set = set(
        (h, m) for (h, m), v in house_month_any.items() if v == 0
    )

    # Add flag to each appliance df
    result = {}
    for app_col, df in all_appliance_dfs.items():
        if df is None or df.empty:
            result[app_col] = df
            continue
        df = df.copy()
        df["is_vacant"] = df.apply(
            lambda r: 1 if (r["house_id"], r["yearmonth"]) in vacant_set else 0,
            axis=1
        )
        result[app_col] = df

    return result

# =============================================================================
#  MAIN PIPELINE
# =============================================================================

def run_preprocessing():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    houses = discover_houses(DATA_ROOT)
    print(f"\n{'='*70}")
    print(f"  PLEGMA PREPROCESSING PIPELINE")
    print(f"  Houses found: {len(houses)}")
    print(f"{'='*70}")

    # --- Pass 1: load all environmental data for synthetic temp model ---
    print("\n[1/4] Building synthetic temperature model...")
    all_env_hourly = []
    for house_dir in houses:
        env_raw = load_environmental(house_dir)
        if env_raw is not None:
            all_env_hourly.append(compute_hourly_env(env_raw))
        else:
            all_env_hourly.append(None)

    synth_model = build_synth_temp_model(all_env_hourly)
    if synth_model:
        print("  Synthetic temperature model trained successfully.")
    else:
        print("  [WARN] Could not build synthetic temperature model.")

    # --- Pass 2: process each house ---
    print("\n[2/4] Processing houses...")

    # Accumulate per appliance
    appliance_data: dict[str, list] = {}

    for h_idx, house_dir in enumerate(houses):
        raw_name = house_dir.name  # e.g. House_01
        num_str  = raw_name.split("_")[-1].zfill(2)
        house_id = f"PLEGMA_House_{num_str}"
        print(f"\n  --- {house_id} ---")

        # Load raw electric
        raw = load_electric_raw(house_dir)
        if raw is None:
            print(f"  [SKIP] No electric data")
            continue

        # Detect appliance columns
        app_cols = [c for c in raw.columns if c.lower() not in NON_APPLIANCE_COLS]
        if not app_cols:
            print(f"  [SKIP] No appliance columns")
            continue

        # Load metadata
        app_meta_all = load_appliance_metadata(house_dir)

        # Sociodemographic features dropped — not available in other datasets
        socio = {}

        # Load + process environmental
        env_hourly = all_env_hourly[h_idx]
        if env_hourly is not None and synth_model is not None:
            env_hourly = fill_synthetic_temp(env_hourly, synth_model)
        if env_hourly is None:
            # Create empty env frame to allow merge
            env_hourly = pd.DataFrame(columns=["timestamp","external_temperature",
                                                "internal_temperature","internal_humidity",
                                                "external_humidity"])

        print(f"  Appliances: {app_cols}")

        for app_col in app_cols:
            # Skip unwanted appliances
            if app_col.lower() in SKIP_APPLIANCES:
                print(f"    [SKIP] {app_col} — excluded")
                continue

            # Get threshold from metadata
            meta = app_meta_all.get(app_col.lower(), {})
            threshold_w = meta.get("threshold", 0)

            # Resolve canonical name
            canonical = CANONICAL_NAMES.get(app_col.lower(), app_col.upper())

            print(f"    Processing {app_col} -> {canonical} (threshold={threshold_w}W)...")

            try:
                hourly = compute_hourly_appliance(raw, app_col, threshold_w)
            except Exception as e:
                print(f"    [ERROR] {e}")
                continue

            try:
                monthly_df = engineer_monthly_features(
                    hourly, env_hourly, app_col, house_id, meta, socio
                )
            except Exception as e:
                print(f"    [ERROR] feature engineering: {e}")
                continue

            if monthly_df.empty:
                print(f"    [SKIP] No usable months")
                continue

            # Rename appliance column to canonical name
            monthly_df["appliance"] = canonical

            print(f"    -> {len(monthly_df)} months")

            if canonical not in appliance_data:
                appliance_data[canonical] = []
            appliance_data[canonical].append(monthly_df)

    # --- Pass 3: label vacant months ---
    print("\n[3/4] Labeling vacant months...")
    combined_raw: dict[str, pd.DataFrame] = {}
    for app_col, frames in appliance_data.items():
        if frames:
            combined_raw[app_col] = pd.concat(frames, ignore_index=True)

    combined_labeled = label_vacant_months(combined_raw)

    # --- Pass 4: save ---
    print("\n[4/4] Saving combined CSVs...")
    for app_col, df in combined_labeled.items():
        if df is None or df.empty:
            continue
        out_path = OUTPUT_DIR / f"combined_{app_col}.csv"
        df.to_csv(out_path, index=False)
        n_houses  = df["house_id"].nunique()
        n_months  = len(df)
        n_vacant  = df["is_vacant"].sum()
        print(f"  {app_col:<25} → {out_path.name}  "
              f"({n_houses} houses, {n_months} months, {n_vacant} vacant)")

    print(f"\n  All files saved to: {OUTPUT_DIR.resolve()}")
    print(f"\n{'='*70}")
    print(f"  PREPROCESSING COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_preprocessing()
