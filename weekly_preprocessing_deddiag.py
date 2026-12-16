"""
=============================================================================
  WEEKLY PREPROCESSING — DEDDIAG
  -----------------------------------------------------------------------
  Adapts deddiag_preprocessing.py to produce ISO calendar-week CSVs.
  Reuses exact same raw data loading and hourly aggregation logic.

  Source : DEDDIAG_Dataset/house_NN/house_NN/item_XXXX_data.tsv.gz
  Output : weekly_preprocessed/deddiag/
             combined_FRIDGE_deddiag_weekly.csv
             combined_WASHING_MACHINE_deddiag_weekly.csv
=============================================================================
"""
import warnings, numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")

DEDDIAG_ROOT = Path(r"W:\Projects\Grad Project\Original_Datasets\DEDDIAG_Dataset\DEDDIAG_Dataset")
OUTPUT_DIR   = Path(r"W:\Projects\Grad Project\weekly_preprocessed\deddiag")

CANONICAL_MAP = {"refrigerator":"FRIDGE","washing machine":"WASHING_MACHINE"}
DE_THRESHOLD  = {"FRIDGE":10,"WASHING_MACHINE":50}
SEASONS       = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
MIN_DAYS      = 5
MIN_WEEKS     = 8

KARLSRUHE_CLIMATE = {
    1:{"mean":2.0,"max":5.0,"min":-1.0,"hum":83},
    2:{"mean":3.5,"max":7.5,"min":-0.5,"hum":78},
    3:{"mean":7.5,"max":12.5,"min":2.5,"hum":72},
    4:{"mean":12.0,"max":17.5,"min":6.5,"hum":66},
    5:{"mean":16.5,"max":22.0,"min":11.0,"hum":67},
    6:{"mean":20.0,"max":25.5,"min":14.5,"hum":66},
    7:{"mean":22.0,"max":27.5,"min":16.5,"hum":66},
    8:{"mean":21.5,"max":27.0,"min":16.0,"hum":67},
    9:{"mean":17.0,"max":22.5,"min":11.5,"hum":73},
    10:{"mean":11.5,"max":16.0,"min":7.0,"hum":79},
    11:{"mean":6.0,"max":9.5,"min":2.5,"hum":84},
    12:{"mean":2.5,"max":5.5,"min":-0.5,"hum":84},
}

# ── reuse deddiag_preprocessing.py helpers verbatim ──────────────────────────
def read_items(house_inner: Path) -> dict:
    path = house_inner / "items.tsv"
    if not path.exists(): return {}
    df = pd.read_csv(path, sep="\t")
    result = {}
    for _, row in df.iterrows():
        category = str(row.get("category","")).strip().lower()
        canon = CANONICAL_MAP.get(category)
        if canon:
            result[int(row["item_id"])] = canon
    return result

def load_item_data(house_inner: Path, item_id: int) -> pd.DataFrame | None:
    path = house_inner / f"item_{item_id:04d}_data.tsv.gz"
    if not path.exists(): return None
    try:
        df = pd.read_csv(path, sep="\t", compression="gzip")
        df["time"]  = pd.to_datetime(df["time"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"],errors="coerce").fillna(0).clip(lower=0)
        df = df.dropna(subset=["time"]).sort_values("time")
        return df[["time","value"]].rename(
            columns={"time":"timestamp","value":"active_power"})
    except Exception as e:
        print(f"    [WARN] item {item_id}: {e}"); return None

def to_hourly(raw: pd.DataFrame, threshold_w: float) -> pd.DataFrame:
    work = raw.set_index("timestamp")
    diffs = work.index.to_series().diff().dt.total_seconds().dropna()
    sample_sec = max(1, int(diffs.median()))
    kwh_h    = (work["active_power"]*sample_sec/3_600_000).resample("h").sum()
    active_h = (work["active_power"]>threshold_w).resample("h").sum()*(sample_sec/60)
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
        clim   = KARLSRUHE_CLIMATE[month]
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
            "int_temp_mean":   clim["mean"]+4.0,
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
    print(f"\n{'='*60}\n  WEEKLY PREPROCESSING — DEDDIAG\n{'='*60}\n")
    house_dirs = sorted([d for d in DEDDIAG_ROOT.iterdir()
                         if d.is_dir() and d.name.startswith("house_")])
    print(f"  Found {len(house_dirs)} house directories\n")
    all_data: dict[str,list] = {}
    for house_dir in house_dirs:
        inner    = house_dir / house_dir.name
        if not inner.exists(): inner = house_dir
        house_id = f"DEDDIAG_{house_dir.name}"
        print(f"  {house_id}...")
        items = read_items(inner)
        if not items:
            print("    [SKIP] no items.tsv"); continue
        for item_id, appliance in items.items():
            raw = load_item_data(inner, item_id)
            if raw is None or len(raw)==0:
                print(f"    [SKIP] item {item_id}: no data"); continue
            print(f"    {appliance} (item {item_id}): {len(raw):,} rows  "
                  f"{raw['timestamp'].min().date()} to {raw['timestamp'].max().date()}")
            hourly = to_hourly(raw, DE_THRESHOLD.get(appliance,10))
            wkly   = to_weekly(hourly, appliance, house_id)
            if len(wkly) < MIN_WEEKS:
                print(f"    [SKIP] only {len(wkly)} weeks"); continue
            print(f"    -> {len(wkly)} weeks  mean={wkly['kwh_total'].mean():.3f} kWh")
            all_data.setdefault(appliance,[]).append(wkly)

    print(f"\n  Saving...")
    summary = []
    for appliance, parts in all_data.items():
        df  = pd.concat(parts, ignore_index=True)
        out = OUTPUT_DIR / f"combined_{appliance}_deddiag_weekly.csv"
        df.to_csv(out, index=False)
        nh  = df["house_id"].nunique()
        nw  = len(df)
        print(f"  [SAVED] {out.name}  ({nh} houses, {nw} weeks)")
        summary.append({"appliance":appliance,"houses":nh,"weeks":nw,
                        "mean_kwh_week":round(df["kwh_total"].mean(),3)})
    pd.DataFrame(summary).to_csv(OUTPUT_DIR/"deddiag_weekly_summary.csv",index=False)
    print(f"\n{'='*60}\n  DEDDIAG WEEKLY PREPROCESSING COMPLETE\n{'='*60}\n")

if __name__ == "__main__":
    run()
