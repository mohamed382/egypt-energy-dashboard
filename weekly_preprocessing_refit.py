"""
=============================================================================
  WEEKLY PREPROCESSING — REFIT
  -----------------------------------------------------------------------
  Adapts refit_preprocessing.py to produce ISO calendar-week CSVs.
  Uses same appliance mapping and loading logic.

  Source : REFIT_Dataset/House_N.csv
  Output : weekly_preprocessed/refit/
             combined_FRIDGE_refit_weekly.csv
             combined_WASHING_MACHINE_refit_weekly.csv
=============================================================================
"""
import warnings, numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")

REFIT_ROOT = Path(r"W:\Projects\Grad Project\Original_Datasets\REFIT_Dataset")
OUTPUT_DIR = Path(r"W:\Projects\Grad Project\weekly_preprocessed\refit")

SKIP_HOUSES = {11,12,13,21}
MIN_DAYS    = 5
MIN_WEEKS   = 8

# Identical to refit_preprocessing.py
REFIT_APPLIANCE_MAP = {
    1:{"FRIDGE":[1],"WASHING_MACHINE":[5]},
    2:{"FRIDGE":[1],"WASHING_MACHINE":[2]},
    3:{"FRIDGE":[2],"WASHING_MACHINE":[6]},
    4:{"FRIDGE":[1,2,3],"WASHING_MACHINE":[4,5]},
    5:{"FRIDGE":[1],"WASHING_MACHINE":[3]},
    6:{"WASHING_MACHINE":[2]},
    7:{"FRIDGE":[1],"WASHING_MACHINE":[5]},
    8:{"FRIDGE":[1],"WASHING_MACHINE":[4]},
    9:{"FRIDGE":[1],"WASHING_MACHINE":[3]},
    10:{"FRIDGE":[4],"WASHING_MACHINE":[5]},
    15:{"FRIDGE":[1],"WASHING_MACHINE":[3]},
    16:{"FRIDGE":[1,2],"WASHING_MACHINE":[5]},
    17:{"FRIDGE":[2],"WASHING_MACHINE":[4]},
    18:{"FRIDGE":[1,2,3],"WASHING_MACHINE":[5]},
    19:{"FRIDGE":[1],"WASHING_MACHINE":[2]},
    20:{"FRIDGE":[1],"WASHING_MACHINE":[4]},
}
UK_THRESHOLD = {"FRIDGE":10,"WASHING_MACHINE":50}
SEASONS      = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}

# Loughborough climate (same as refit_preprocessing.py)
UK_CLIMATE = {
    1:{"mean":3.5,"max":6.5,"min":0.5,"hum":82},
    2:{"mean":3.8,"max":7.0,"min":0.6,"hum":78},
    3:{"mean":6.2,"max":10.0,"min":2.4,"hum":74},
    4:{"mean":8.5,"max":13.0,"min":4.0,"hum":71},
    5:{"mean":11.8,"max":16.5,"min":7.1,"hum":70},
    6:{"mean":14.7,"max":19.5,"min":9.9,"hum":69},
    7:{"mean":16.8,"max":21.5,"min":12.1,"hum":70},
    8:{"mean":16.6,"max":21.3,"min":11.9,"hum":71},
    9:{"mean":13.8,"max":18.0,"min":9.6,"hum":75},
    10:{"mean":10.2,"max":14.0,"min":6.4,"hum":80},
    11:{"mean":6.4,"max":9.5,"min":3.3,"hum":82},
    12:{"mean":4.1,"max":7.0,"min":1.2,"hum":83},
}

def load_refit_house(house_num: int) -> pd.DataFrame | None:
    path = REFIT_ROOT / f"House_{house_num}.csv"
    if not path.exists(): return None
    try:
        df = pd.read_csv(path, low_memory=False)
        ts_col = df.columns[0]
        df[ts_col] = pd.to_datetime(df[ts_col], dayfirst=True, errors="coerce")
        df = df.rename(columns={ts_col:"timestamp"})
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
        return df.reset_index(drop=True)
    except Exception as e:
        print(f"  [ERROR] House_{house_num}: {e}"); return None

def detect_sample_sec(df: pd.DataFrame) -> int:
    diffs = df["timestamp"].diff().dt.total_seconds().dropna()
    return max(1, int(diffs.median()))

def to_hourly(df: pd.DataFrame, power_cols: list,
              threshold_w: float, sample_sec: int) -> pd.DataFrame:
    work = df[["timestamp"]+power_cols].copy()
    for c in power_cols:
        work[c] = pd.to_numeric(work[c],errors="coerce").fillna(0).clip(lower=0)
    work["_power"] = work[power_cols].sum(axis=1)
    work = work.set_index("timestamp")
    kwh_h    = (work["_power"]*sample_sec/3_600_000).resample("h").sum()
    active_h = (work["_power"]>threshold_w).resample("h").sum()*(sample_sec/60)
    return pd.DataFrame({"kwh":kwh_h,"active_min":active_h}).reset_index()

def to_weekly(hourly: pd.DataFrame, appliance: str, house_id: str) -> pd.DataFrame:
    h = hourly.copy()
    h["timestamp"] = pd.to_datetime(h["timestamp"])
    h["iso_year"]  = h["timestamp"].dt.isocalendar().year.astype(int)
    h["iso_week"]  = h["timestamp"].dt.isocalendar().week.astype(int)
    h["weekday"]   = h["timestamp"].dt.weekday
    h["month"]     = h["timestamp"].dt.month
    h["hour"]      = h["timestamp"].dt.hour
    rows = []
    for (yr, wk), grp in h.groupby(["iso_year","iso_week"]):
        days = grp["timestamp"].dt.normalize().unique()
        if len(days) < MIN_DAYS: continue
        month  = int(grp["month"].mode()[0])
        season = SEASONS[month]
        clim   = UK_CLIMATE[month]
        kwh_total  = float(grp["kwh"].sum())
        amin_total = float(grp["active_min"].sum())
        n_wd = int((grp["weekday"]<5).groupby(grp["timestamp"].dt.normalize()).any().sum())
        n_we = int((grp["weekday"]>=5).groupby(grp["timestamp"].dt.normalize()).any().sum())
        on   = grp[grp["active_min"]>0]
        n_act= int(grp.groupby(grp["timestamp"].dt.normalize())["active_min"].sum().gt(0).sum())
        peak_h= int(grp.groupby("hour")["active_min"].sum().idxmax()) if len(on)>0 else -1
        tot_am= float(grp["active_min"].sum())
        we_am = float(grp[grp["weekday"]>=5]["active_min"].sum())
        rows.append({
            "house_id":        house_id,
            "appliance":       appliance,
            "iso_year":        int(yr),
            "iso_week":        int(wk),
            "week_start":      str(days.min().date()),
            "week_end":        str(days.max().date()),
            "month":           month,
            "season":          season,
            "is_summer":       1 if season==2 else 0,
            "is_winter":       1 if season==0 else 0,
            "n_days_present":  len(days),
            "n_weekdays":      n_wd,
            "n_weekends":      n_we,
            "kwh_total":       round(kwh_total,4),
            "active_min_total":round(amin_total,2),
            "is_device_off":   1 if kwh_total==0 else 0,
            "ext_temp_mean":   clim["mean"],
            "ext_temp_max":    clim["max"],
            "ext_temp_min":    clim["min"],
            "ext_temp_std":    (clim["max"]-clim["min"])/4.0,
            "int_temp_mean":   clim["mean"]+3.0,
            "ext_hum_mean":    float(clim["hum"]),
            "n_active_days":   n_act,
            "n_off_days":      len(days)-n_act,
            "peak_hour":       peak_h,
            "weekend_ratio":   round(we_am/tot_am,4) if tot_am>0 else 0.0,
            "avg_daily_amin_on":round(on["active_min"].sum()/n_act,2)
                                if n_act>0 else 0.0,
        })
    if not rows: return pd.DataFrame()
    res = pd.DataFrame(rows).sort_values(["iso_year","iso_week"]).reset_index(drop=True)
    v   = res["kwh_total"].values
    n   = len(v)
    res["kwh_lag1w"]        = [v[i-1] if i>=1 else np.nan for i in range(n)]
    res["kwh_lag2w"]        = [v[i-2] if i>=2 else np.nan for i in range(n)]
    res["kwh_lag4w"]        = [v[i-4] if i>=4 else np.nan for i in range(n)]
    res["kwh_roll4_mean"]   = [float(np.mean(v[max(0,i-3):i+1])) for i in range(n)]
    res["kwh_roll4_std"]    = [float(np.std(v[max(0,i-3):i+1]))
                                if i>=3 else np.nan for i in range(n)]
    res["kwh_same_week_ly"] = [v[i-52] if i>=52 else np.nan for i in range(n)]
    res["house_mean_cons"]  = float(res["kwh_total"].mean())
    return res

def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}\n  WEEKLY PREPROCESSING — REFIT\n{'='*60}\n")
    valid_houses = sorted([h for h in REFIT_APPLIANCE_MAP if h not in SKIP_HOUSES])
    print(f"  Processing {len(valid_houses)} houses: {valid_houses}\n")
    all_data: dict[str,list] = {}
    for hnum in valid_houses:
        house_id = f"REFIT_House_{hnum:02d}"
        print(f"  {house_id}...")
        raw = load_refit_house(hnum)
        if raw is None: continue
        sample_sec = detect_sample_sec(raw)
        print(f"    rows={len(raw):,}  interval={sample_sec}s  "
              f"{raw['timestamp'].min().date()} to {raw['timestamp'].max().date()}")
        for appliance, col_indices in REFIT_APPLIANCE_MAP[hnum].items():
            power_cols = [f"Appliance{i}" for i in col_indices
                          if f"Appliance{i}" in raw.columns]
            if not power_cols:
                print(f"    [SKIP] {appliance}: cols not found"); continue
            hourly = to_hourly(raw, power_cols,
                               UK_THRESHOLD[appliance], sample_sec)
            wkly   = to_weekly(hourly, appliance, house_id)
            if len(wkly) < MIN_WEEKS:
                print(f"    [SKIP] {appliance}: only {len(wkly)} weeks"); continue
            print(f"    {appliance:<20}: {len(wkly):>3} weeks  "
                  f"mean={wkly['kwh_total'].mean():.3f} kWh")
            all_data.setdefault(appliance,[]).append(wkly)
    print(f"\n  Saving...")
    summary = []
    for appliance, parts in all_data.items():
        df  = pd.concat(parts, ignore_index=True)
        out = OUTPUT_DIR / f"combined_{appliance}_refit_weekly.csv"
        df.to_csv(out, index=False)
        nh  = df["house_id"].nunique()
        nw  = len(df)
        print(f"  [SAVED] {out.name}  ({nh} houses, {nw} weeks)")
        summary.append({"appliance":appliance,"houses":nh,"weeks":nw,
                        "mean_kwh_week":round(df["kwh_total"].mean(),3)})
    pd.DataFrame(summary).to_csv(OUTPUT_DIR/"refit_weekly_summary.csv",index=False)
    print(f"\n{'='*60}\n  REFIT WEEKLY PREPROCESSING COMPLETE\n{'='*60}\n")

if __name__ == "__main__":
    run()
