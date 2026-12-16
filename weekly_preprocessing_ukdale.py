"""
=============================================================================
  WEEKLY PREPROCESSING — UK-DALE
  -----------------------------------------------------------------------
  Adapts ukdale_preprocessing.py to produce ISO calendar-week CSVs.
  Uses pandas read_hdf (PyTables) — same approach that worked before.

  Source : C:/Users/iMohamed/Desktop/ukdale.h5
           UKDALE_DATASET/ukdale-metadata/buildingN.yaml
  Output : weekly_preprocessed/ukdale/
             combined_FRIDGE_ukdale_weekly.csv
             combined_WASHING_MACHINE_ukdale_weekly.csv
             combined_WATER_HEATER_ukdale_weekly.csv
=============================================================================
"""
import warnings, numpy as np, pandas as pd, yaml
from pathlib import Path
warnings.filterwarnings("ignore")

UKDALE_H5    = Path(r"C:/Users/iMohamed/Desktop/ukdale.h5")
METADATA_DIR = Path(r"W:/Projects/Grad Project/Original_Datasets/UKDALE_DATASET/ukdale-metadata")
OUTPUT_DIR   = Path(r"W:\Projects\Grad Project\weekly_preprocessed/ukdale")

SAMPLE_SEC   = 6
MIN_DAYS     = 5
MIN_WEEKS    = 8

CANONICAL_MAP = {
    "fridge":"FRIDGE","fridge freezer":"FRIDGE",
    "washing_machine":"WASHING_MACHINE","washer dryer":"WASHING_MACHINE",
    "boiler":"WATER_HEATER",
}
UK_THRESHOLD = {"FRIDGE":10,"WASHING_MACHINE":50,"WATER_HEATER":100}
SEASONS      = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}

LONDON_CLIMATE = {
    1:{"mean":5.2,"max":8.1,"min":2.4,"hum":80},
    2:{"mean":5.3,"max":8.6,"min":2.1,"hum":76},
    3:{"mean":7.5,"max":11.5,"min":3.6,"hum":71},
    4:{"mean":10.1,"max":14.9,"min":5.3,"hum":65},
    5:{"mean":13.5,"max":18.5,"min":8.5,"hum":65},
    6:{"mean":16.5,"max":21.8,"min":11.2,"hum":64},
    7:{"mean":18.7,"max":24.1,"min":13.3,"hum":64},
    8:{"mean":18.6,"max":23.8,"min":13.4,"hum":66},
    9:{"mean":15.7,"max":20.4,"min":11.0,"hum":72},
    10:{"mean":11.8,"max":15.8,"min":7.9,"hum":78},
    11:{"mean":8.0,"max":11.0,"min":5.0,"hum":82},
    12:{"mean":5.6,"max":8.2,"min":3.0,"hum":82},
}

# ── YAML parsing (identical to ukdale_preprocessing.py) ─────────────────────
def parse_yaml_appliances(building_num: int) -> dict:
    yaml_path = METADATA_DIR / f"building{building_num}.yaml"
    if not yaml_path.exists(): return {}
    with open(yaml_path,"r") as f:
        data = yaml.safe_load(f)
    result = {}
    for app in data.get("appliances",[]):
        name  = str(app.get("original_name","")).lower().strip()
        atype = str(app.get("type","")).lower().strip()
        canon = CANONICAL_MAP.get(name) or CANONICAL_MAP.get(atype)
        if not canon: continue
        meters = app.get("meters",[])
        if not meters or meters[0]==0: continue
        result[meters[0]] = canon
    return result

# ── HDF5 reading (identical to ukdale_preprocessing.py) ─────────────────────
def read_meter(building_num: int, meter_num: int) -> pd.DataFrame | None:
    key = f"/building{building_num}/elec/meter{meter_num}/table"
    try:
        df = pd.read_hdf(str(UKDALE_H5), key=key)
        if "index" not in df.columns or "values_block_0" not in df.columns:
            return None
        ts    = pd.to_datetime(df["index"].astype("int64"), unit="ns", errors="coerce")
        power = df["values_block_0"].astype(float).clip(lower=0)
        out   = pd.DataFrame({"timestamp":ts,"active_power":power})
        return out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    except Exception as e:
        print(f"    ERROR meter {meter_num}: {e}"); return None

# ── Hourly (identical to ukdale_preprocessing.py) ───────────────────────────
def to_hourly(raw: pd.DataFrame, threshold_w: float) -> pd.DataFrame:
    work  = raw.set_index("timestamp")
    kwh_h    = (work["active_power"]*SAMPLE_SEC/3_600_000).resample("h").sum()
    active_h = (work["active_power"]>threshold_w).resample("h").sum()*(SAMPLE_SEC/60)
    return pd.DataFrame({"kwh":kwh_h,"active_min":active_h}).reset_index()

# ── Weekly ───────────────────────────────────────────────────────────────────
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
        clim   = LONDON_CLIMATE[month]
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
    print(f"\n{'='*60}\n  WEEKLY PREPROCESSING — UK-DALE\n{'='*60}\n")
    import h5py
    with h5py.File(str(UKDALE_H5),"r") as f:
        buildings = sorted([k for k in f.keys() if k.startswith("building")])
    print(f"  Buildings: {buildings}\n")
    all_data: dict[str,list] = {}
    for bld in buildings:
        bnum     = int(bld.replace("building",""))
        house_id = f"UKDALE_Building{bnum}"
        print(f"  {house_id}...")
        meter_map = parse_yaml_appliances(bnum)
        if not meter_map:
            print("    [SKIP] no appliances in YAML"); continue
        canon_meters: dict[str,list] = {}
        for meter, canon in meter_map.items():
            canon_meters.setdefault(canon,[]).append(meter)
        for canon, meters in canon_meters.items():
            print(f"    {canon} (meters {meters})...")
            raws = [r for m in meters
                    for r in [read_meter(bnum, m)] if r is not None and len(r)>0]
            if not raws:
                print("      no data"); continue
            if len(raws)==1:
                raw = raws[0]
            else:
                parts = [df.set_index("timestamp")["active_power"]
                           .resample("6s").mean().fillna(0) for df in raws]
                summed = parts[0]
                for p in parts[1:]: summed = summed.add(p, fill_value=0)
                raw = summed.reset_index()
                raw.columns = ["timestamp","active_power"]
            print(f"      rows={len(raw):,}  "
                  f"{raw['timestamp'].min().date()} to {raw['timestamp'].max().date()}")
            hourly = to_hourly(raw, UK_THRESHOLD.get(canon,50))
            wkly   = to_weekly(hourly, canon, house_id)
            if len(wkly) < MIN_WEEKS:
                print(f"      [SKIP] only {len(wkly)} weeks"); continue
            print(f"      -> {len(wkly)} weeks  mean={wkly['kwh_total'].mean():.3f} kWh")
            all_data.setdefault(canon,[]).append(wkly)
    print(f"\n  Saving...")
    summary = []
    for appliance, parts in all_data.items():
        df  = pd.concat(parts, ignore_index=True)
        out = OUTPUT_DIR / f"combined_{appliance}_ukdale_weekly.csv"
        df.to_csv(out, index=False)
        nh  = df["house_id"].nunique()
        nw  = len(df)
        print(f"  [SAVED] {out.name}  ({nh} houses, {nw} weeks)")
        summary.append({"appliance":appliance,"houses":nh,"weeks":nw,
                        "mean_kwh_week":round(df["kwh_total"].mean(),3)})
    pd.DataFrame(summary).to_csv(OUTPUT_DIR/"ukdale_weekly_summary.csv",index=False)
    print(f"\n{'='*60}\n  UK-DALE WEEKLY PREPROCESSING COMPLETE\n{'='*60}\n")

if __name__ == "__main__":
    run()
