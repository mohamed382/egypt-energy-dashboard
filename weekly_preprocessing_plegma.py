"""
=============================================================================
  WEEKLY PREPROCESSING — PLEGMA
  -----------------------------------------------------------------------
  Adapts plegma_preprocessing.py to produce ISO calendar-week CSVs.
  Reuses exact same raw data loading and hourly aggregation logic.
  Week = Monday-Sunday (ISO). Partial weeks < MIN_DAYS dropped.

  Source : PlegmaDataset_Clean/Clean_Dataset/House_XX/Electric_data/*.csv
  Output : weekly_preprocessed/plegma/
             combined_FRIDGE_plegma_weekly.csv
             combined_WASHING_MACHINE_plegma_weekly.csv
             combined_WATER_HEATER_plegma_weekly.csv
             combined_AC_plegma_weekly.csv
=============================================================================
"""
import warnings, numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG  (keep paths identical to plegma_preprocessing.py)
# =============================================================================
DATA_ROOT  = Path(r"W:\Projects\Grad Project\Original_Datasets\PlegmaDataset_Clean\Clean_Dataset")
OUTPUT_DIR = Path(r"W:\Projects\Grad Project\weekly_preprocessed\plegma")

CANONICAL_NAMES = {
    "ac_1":"AC","ac_2":"AC","ac_3":"AC",
    "fridge":"FRIDGE","fridge_1":"FRIDGE","fridge_2":"FRIDGE",
    "boiler":"WATER_HEATER","washing_machine":"WASHING_MACHINE",
}
SKIP_APPLIANCES = {"dishwasher","kettle"}
NON_APPLIANCE_COLS = {"timestamp","v","a","p_agg","issues"}

THRESHOLDS_W = {"FRIDGE":10,"WASHING_MACHINE":50,"WATER_HEATER":50,"AC":50}
SEASONS      = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
SAMPLE_SEC   = 10          # PLEGMA native interval
MIN_DAYS     = 5           # drop weeks with fewer valid days
MIN_WEEKS    = 8           # minimum weeks to keep a house

GREEK_CLIMATE = {
    1:{"mean":9.6,"max":13.4,"min":5.8,"hum":70},
    2:{"mean":10.5,"max":14.4,"min":6.6,"hum":67},
    3:{"mean":12.8,"max":17.1,"min":8.5,"hum":64},
    4:{"mean":16.5,"max":21.3,"min":11.7,"hum":59},
    5:{"mean":21.4,"max":26.6,"min":16.2,"hum":55},
    6:{"mean":26.3,"max":32.0,"min":20.6,"hum":44},
    7:{"mean":29.1,"max":34.7,"min":23.5,"hum":38},
    8:{"mean":29.0,"max":34.5,"min":23.5,"hum":38},
    9:{"mean":24.7,"max":30.0,"min":19.4,"hum":48},
    10:{"mean":19.4,"max":24.2,"min":14.6,"hum":59},
    11:{"mean":14.5,"max":18.9,"min":10.1,"hum":68},
    12:{"mean":11.0,"max":14.9,"min":7.1,"hum":72},
}

# =============================================================================
#  RAW LOADING  (identical to plegma_preprocessing.py)
# =============================================================================
def load_electric_raw(house_dir: Path) -> pd.DataFrame | None:
    elec_dir = house_dir / "Electric_data"
    if not elec_dir.exists():
        return None
    csvs = sorted(elec_dir.glob("*.csv"))
    if not csvs:
        return None
    parts = []
    for csv in csvs:
        try:
            df = pd.read_csv(csv, low_memory=False)
            df.columns = [c.strip().lower() for c in df.columns]
            parts.append(df)
        except Exception as e:
            print(f"    [WARN] {csv.name}: {e}")
    if not parts:
        return None
    raw = pd.concat(parts, ignore_index=True)
    raw["timestamp"] = pd.to_datetime(raw.get("timestamp", raw.get("time","")),
                                      errors="coerce")
    raw = raw.dropna(subset=["timestamp"]).sort_values("timestamp")
    return raw.reset_index(drop=True)

def load_appliance_metadata(house_dir: Path) -> dict:
    meta_path = house_dir / "Electric_data" / "appliances_metadata.csv"
    if not meta_path.exists():
        return {}
    try:
        df = pd.read_csv(meta_path)
        df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
        name_col = next((c for c in df.columns
                         if "appliance" in c or "name" in c), df.columns[0])
        result = {}
        for _, row in df.iterrows():
            app = str(row[name_col]).strip().lower()
            result[app] = {
                "threshold": float(row.get("threshold_[w]",
                                   row.get("threshold", 0)) or 0),
            }
        return result
    except:
        return {}

# =============================================================================
#  HOURLY AGGREGATION  (same logic, just parametrised)
# =============================================================================
def to_hourly(raw: pd.DataFrame, col: str,
              threshold_w: float) -> pd.DataFrame:
    work = raw[["timestamp", col]].copy()
    work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0).clip(lower=0)
    work = work.set_index("timestamp")
    kwh_h    = (work[col] * SAMPLE_SEC / 3_600_000).resample("h").sum()
    active_h = (work[col] > threshold_w).resample("h").sum() * (SAMPLE_SEC / 60)
    return pd.DataFrame({"kwh": kwh_h, "active_min": active_h}).reset_index()

# =============================================================================
#  WEEKLY AGGREGATION
# =============================================================================
def to_weekly(hourly: pd.DataFrame,
              appliance: str, house_id: str) -> pd.DataFrame:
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
        if len(days) < MIN_DAYS:
            continue
        month      = int(grp["month"].mode()[0])
        season     = SEASONS[month]
        clim       = GREEK_CLIMATE[month]
        kwh_total  = float(grp["kwh"].sum())
        amin_total = float(grp["active_min"].sum())
        n_wd       = int((grp["weekday"]<5).groupby(grp["timestamp"].dt.normalize()).any().sum())
        n_we       = int((grp["weekday"]>=5).groupby(grp["timestamp"].dt.normalize()).any().sum())
        on         = grp[grp["active_min"]>0]
        n_act      = int(grp.groupby(grp["timestamp"].dt.normalize())["active_min"].sum().gt(0).sum())
        peak_h     = int(grp.groupby("hour")["active_min"].sum().idxmax()) \
                     if len(on)>0 else -1
        tot_am     = float(grp["active_min"].sum())
        we_am      = float(grp[grp["weekday"]>=5]["active_min"].sum())
        rows.append({
            "house_id":         house_id,
            "appliance":        appliance,
            "iso_year":         int(yr),
            "iso_week":         int(wk),
            "week_start":       str(days.min().date()),
            "week_end":         str(days.max().date()),
            "month":            month,
            "season":           season,
            "is_summer":        1 if season==2 else 0,
            "is_winter":        1 if season==0 else 0,
            "n_days_present":   len(days),
            "n_weekdays":       n_wd,
            "n_weekends":       n_we,
            "kwh_total":        round(kwh_total,4),
            "active_min_total": round(amin_total,2),
            "is_device_off":    1 if kwh_total==0 else 0,
            "ext_temp_mean":    clim["mean"],
            "ext_temp_max":     clim["max"],
            "ext_temp_min":     clim["min"],
            "ext_temp_std":     (clim["max"]-clim["min"])/4.0,
            "int_temp_mean":    clim["mean"]+3.0,
            "ext_hum_mean":     float(clim["hum"]),
            "n_active_days":    n_act,
            "n_off_days":       len(days)-n_act,
            "peak_hour":        peak_h,
            "weekend_ratio":    round(we_am/tot_am,4) if tot_am>0 else 0.0,
            "avg_daily_amin_on":round(on["active_min"].sum()/n_act,2)
                                if n_act>0 else 0.0,
        })

    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows).sort_values(["iso_year","iso_week"]).reset_index(drop=True)
    v   = res["kwh_total"].values
    n   = len(v)
    res["kwh_lag1w"]        = [v[i-1]  if i>=1  else np.nan for i in range(n)]
    res["kwh_lag2w"]        = [v[i-2]  if i>=2  else np.nan for i in range(n)]
    res["kwh_lag4w"]        = [v[i-4]  if i>=4  else np.nan for i in range(n)]
    res["kwh_roll4_mean"]   = [float(np.mean(v[max(0,i-3):i+1])) for i in range(n)]
    res["kwh_roll4_std"]    = [float(np.std(v[max(0,i-3):i+1]))
                                if i>=3 else np.nan for i in range(n)]
    res["kwh_same_week_ly"] = [v[i-52] if i>=52 else np.nan for i in range(n)]
    res["house_mean_cons"]  = float(res["kwh_total"].mean())
    return res

# =============================================================================
#  MAIN
# =============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}\n  WEEKLY PREPROCESSING — PLEGMA\n{'='*60}\n")

    houses = sorted([d for d in DATA_ROOT.iterdir() if d.is_dir()])
    print(f"  Found {len(houses)} house directories\n")

    all_data: dict[str, list] = {}

    for house_dir in houses:
        num_str  = house_dir.name.split("_")[-1].zfill(2)
        house_id = f"PLEGMA_House_{num_str}"
        print(f"  {house_id}...")
        raw = load_electric_raw(house_dir)
        if raw is None:
            print("    [SKIP] no data"); continue
        print(f"    rows={len(raw):,}  "
              f"{raw['timestamp'].min().date()} to {raw['timestamp'].max().date()}")

        meta     = load_appliance_metadata(house_dir)
        app_cols = [c for c in raw.columns if c.lower() not in NON_APPLIANCE_COLS
                    and c.lower() not in SKIP_APPLIANCES]

        # Group columns by canonical name — average multi-channel appliances
        # e.g. ac_1 + ac_2 → averaged into one AC row per week
        canon_cols: dict[str, list] = {}
        for col in app_cols:
            canon = CANONICAL_NAMES.get(col.lower())
            if canon is None:
                continue
            canon_cols.setdefault(canon, []).append(col)

        for canon, cols in canon_cols.items():
            thresh = THRESHOLDS_W.get(canon, 10)
            # Compute weekly data for each channel separately
            channel_wklys = []
            for col in cols:
                col_thresh = meta.get(col.lower(),{}).get("threshold", thresh)
                hourly = to_hourly(raw, col, col_thresh)
                wkly   = to_weekly(hourly, canon, house_id)
                if len(wkly) >= MIN_WEEKS:
                    channel_wklys.append(wkly)

            if not channel_wklys:
                print(f"    [SKIP] {canon}: no valid weeks across {cols}")
                continue

            if len(channel_wklys) == 1:
                # Single channel — use as-is
                final_wkly = channel_wklys[0]
                print(f"    {canon:<20}: {len(final_wkly):>3} weeks  "
                      f"mean={final_wkly['kwh_total'].mean():.3f} kWh  "
                      f"(1 channel: {cols[0]})")
            else:
                # Multiple channels — average kwh_total per week
                # Align on iso_year + iso_week, average numeric cols
                base = channel_wklys[0].copy()
                kwh_stack = [w.set_index(["iso_year","iso_week"])["kwh_total"]
                             for w in channel_wklys]
                kwh_avg = pd.concat(kwh_stack, axis=1).mean(axis=1)
                # Also average active_min
                amin_stack = [w.set_index(["iso_year","iso_week"])["active_min_total"]
                              for w in channel_wklys]
                amin_avg = pd.concat(amin_stack, axis=1).mean(axis=1)

                final_wkly = base.copy()
                final_wkly = final_wkly.set_index(["iso_year","iso_week"])
                final_wkly["kwh_total"]        = kwh_avg
                final_wkly["active_min_total"] = amin_avg
                final_wkly["is_device_off"]    = (kwh_avg == 0).astype(int)
                final_wkly = final_wkly.reset_index()

                # Recompute lag/rolling features from averaged kwh sequence
                v = final_wkly["kwh_total"].values
                n = len(v)
                final_wkly["kwh_lag1w"]        = [v[i-1]  if i>=1  else np.nan for i in range(n)]
                final_wkly["kwh_lag2w"]        = [v[i-2]  if i>=2  else np.nan for i in range(n)]
                final_wkly["kwh_lag4w"]        = [v[i-4]  if i>=4  else np.nan for i in range(n)]
                final_wkly["kwh_roll4_mean"]   = [float(np.mean(v[max(0,i-3):i+1])) for i in range(n)]
                final_wkly["kwh_roll4_std"]    = [float(np.std(v[max(0,i-3):i+1]))
                                                   if i>=3 else np.nan for i in range(n)]
                final_wkly["kwh_same_week_ly"] = [v[i-52] if i>=52 else np.nan for i in range(n)]
                final_wkly["house_mean_cons"]  = float(final_wkly["kwh_total"].mean())

                print(f"    {canon:<20}: {len(final_wkly):>3} weeks  "
                      f"mean={final_wkly['kwh_total'].mean():.3f} kWh  "
                      f"(avg of {len(cols)} channels: {cols})")

            all_data.setdefault(canon, []).append(final_wkly)

    print(f"\n  Saving...")
    summary = []
    for appliance, parts in all_data.items():
        df  = pd.concat(parts, ignore_index=True)
        out = OUTPUT_DIR / f"combined_{appliance}_plegma_weekly.csv"
        df.to_csv(out, index=False)
        nh = df["house_id"].nunique()
        nw = len(df)
        print(f"  [SAVED] {out.name}  ({nh} houses, {nw} weeks, "
              f"mean={df['kwh_total'].mean():.3f} kWh/week)")
        summary.append({"appliance":appliance,"houses":nh,"weeks":nw,
                        "mean_kwh_week":round(df["kwh_total"].mean(),3)})

    pd.DataFrame(summary).to_csv(OUTPUT_DIR/"plegma_weekly_summary.csv",index=False)
    print(f"\n{'='*60}\n  PLEGMA WEEKLY PREPROCESSING COMPLETE\n{'='*60}\n")

if __name__ == "__main__":
    run()
