"""
=============================================================================
  PLEGMA DATA AUDIT SCRIPT
  -------------------------
  Reads raw per-house data directly from:
    Clean_Dataset/
      House_01/
        Electric_data/      <- YYYY-MM.csv files
        Environmental_data/ <- YYYY-MM.csv files

  OUTPUT
  ------
  Console  : full report printed live
  TXT file : audit_results/House_XX_audit.txt   (one per house)
  CSVs     : audit_results/house_XX_appliance_monthly.csv
             audit_results/house_XX_appliance_gaps.csv
             audit_results/house_XX_appliance_offdays.csv
             audit_results/audit_summary.csv
=============================================================================
"""

import sys
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

DATA_ROOT  = Path(r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean\Clean_Dataset")
OUTPUT_DIR = Path("audit_results")

NON_APPLIANCE_COLS = {"timestamp", "v", "a", "p_agg", "issues"}

APPLIANCE_KEYWORDS = [
    ("washing_machine", "Washer"),
    ("washer",          "Washer"),
    ("boiler",          "Water_Heater"),
    ("water_heater",    "Water_Heater"),
    ("heater",          "Water_Heater"),
    ("fridge",          "Fridge"),
    ("refrigerator",    "Fridge"),
    ("ac",              "AC"),
    ("air_cond",        "AC"),
]

ELECTRIC_SAMPLE_SEC = 10
ACTIVE_MIN_THRESHOLD = 1.0
GAP_FLAG_HOURS = 2

SEASONS = {
    12: "Winter", 1: "Winter",  2: "Winter",
     3: "Spring", 4: "Spring",  5: "Spring",
     6: "Summer", 7: "Summer",  8: "Summer",
     9: "Autumn", 10: "Autumn", 11: "Autumn",
}

# =============================================================================
#  TEE — writes to terminal AND to a file at the same time
# =============================================================================

class Tee:
    """Redirects print() to both stdout and a txt file simultaneously."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.file     = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def close(self):
        self.file.close()
        sys.stdout = self.terminal


# =============================================================================
#  HELPERS
# =============================================================================

def get_season(month):
    return SEASONS.get(month, "Unknown")


def discover_houses(root):
    if not root.exists():
        print(f"[ERROR] Path does not exist: {root}")
        return []
    houses = []
    for i in range(1, 14):
        house_dir = root / f"House_{i:02d}"
        if house_dir.exists():
            houses.append(house_dir)
        else:
            print(f"  [INFO] House_{i:02d} not found — skipping")
    return houses


def load_electric(house_dir):
    elec_dir = house_dir / "Electric_data"
    if not elec_dir.exists():
        print(f"  [WARN] No Electric_data folder in {house_dir.name}")
        return None
    files = sorted(elec_dir.glob("????-??.csv"))
    if not files:
        print(f"  [WARN] No YYYY-MM.csv files in {house_dir.name}/Electric_data")
        return None
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, low_memory=False))
        except Exception as e:
            print(f"  [WARN] Could not read {f.name}: {e}")
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    print(f"  Loaded {len(files)} electric files -> {len(combined):,} rows")
    return combined


def load_environmental(house_dir):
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
    if ts_col:
        df[ts_col] = pd.to_datetime(df[ts_col], dayfirst=True, errors="coerce")
        df = df.rename(columns={ts_col: "Timestamp"})
        df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    print(f"  Loaded {len(files)} environmental files -> {len(df):,} rows")
    return df


def detect_appliances(raw):
    from collections import defaultdict
    candidates = [c for c in raw.columns if c.lower() not in NON_APPLIANCE_COLS]
    groups = defaultdict(list)
    for col in candidates:
        col_lower = col.lower()
        matched = False
        for keyword, canonical in APPLIANCE_KEYWORDS:
            if keyword in col_lower:
                groups[canonical].append(col)
                matched = True
                break
        if not matched:
            groups[col].append(col)
    result = {}
    for canonical, cols in groups.items():
        cols_sorted = sorted(cols)
        if len(cols_sorted) == 1:
            result[canonical] = cols_sorted[0]
        else:
            for i, col in enumerate(cols_sorted, start=1):
                result[f"{canonical}_{i}"] = col
    return result


def to_hourly_active_min(raw, ts_col, power_col):
    df = raw[[ts_col, power_col]].copy()
    df[ts_col] = pd.to_datetime(df[ts_col], dayfirst=True, errors="coerce")
    df = df.dropna(subset=[ts_col])
    df[power_col] = pd.to_numeric(df[power_col], errors="coerce").fillna(0)
    df = df.sort_values(ts_col).set_index(ts_col)
    active = (df[power_col] > 0).resample("h").sum() * (ELECTRIC_SAMPLE_SEC / 60)
    active.name = "Active_Min"
    return active.reset_index().rename(columns={ts_col: "Timestamp"})


# =============================================================================
#  ANALYSIS
# =============================================================================

def analyse_coverage(hourly):
    ts = hourly["Timestamp"]
    start, end = ts.min(), ts.max()
    actual   = len(hourly)
    expected = int((end - start).total_seconds() / 3600) + 1
    return {
        "start"         : start,
        "end"           : end,
        "total_months"  : round((end - start).days / 30.44, 1),
        "actual_hours"  : actual,
        "expected_hours": expected,
        "coverage_pct"  : round(100 * actual / expected, 1) if expected else 0,
        "missing_hours" : expected - actual,
    }


def analyse_gaps(hourly):
    ts    = hourly["Timestamp"].sort_values().reset_index(drop=True)
    diffs = ts.diff().dt.total_seconds() / 3600
    rows  = []
    for i in diffs[diffs > GAP_FLAG_HOURS].index:
        gs = ts.iloc[i - 1]
        ge = ts.iloc[i]
        rows.append({
            "gap_start"    : gs,
            "gap_end"      : ge,
            "duration_h"   : round(diffs.iloc[i], 1),
            "duration_days": round(diffs.iloc[i] / 24, 1),
            "season"       : get_season(gs.month),
            "day_type"     : "Weekend" if gs.weekday() >= 5 else "Weekday",
            "month"        : gs.strftime("%Y-%m"),
        })
    return pd.DataFrame(rows)


def analyse_off_days(hourly):
    daily = hourly.copy()
    daily["Date"] = daily["Timestamp"].dt.date
    daily_sum = daily.groupby("Date")["Active_Min"].sum().reset_index()
    daily_sum["Date"] = pd.to_datetime(daily_sum["Date"])
    daily_sum["off"]  = daily_sum["Active_Min"] <= ACTIVE_MIN_THRESHOLD
    streaks, streak_start, streak_len = [], None, 0
    for _, row in daily_sum.iterrows():
        if row["off"]:
            if streak_start is None:
                streak_start = row["Date"]
            streak_len += 1
        else:
            if streak_start is not None:
                streak_end = streak_start + timedelta(days=streak_len - 1)
                streaks.append({
                    "streak_start": streak_start, "streak_end": streak_end,
                    "days_off": streak_len, "season": get_season(streak_start.month),
                    "day_type": "Weekend" if streak_start.weekday() >= 5 else "Weekday",
                    "month": streak_start.strftime("%Y-%m"),
                })
            streak_start, streak_len = None, 0
    if streak_start is not None:
        streak_end = streak_start + timedelta(days=streak_len - 1)
        streaks.append({
            "streak_start": streak_start, "streak_end": streak_end,
            "days_off": streak_len, "season": get_season(streak_start.month),
            "day_type": "Weekend" if streak_start.weekday() >= 5 else "Weekday",
            "month": streak_start.strftime("%Y-%m"),
        })
    return pd.DataFrame(streaks)


def analyse_monthly(hourly):
    h = hourly.copy()
    h["YearMonth"] = h["Timestamp"].dt.to_period("M")
    monthly = h.groupby("YearMonth").agg(
        total_active_min=("Active_Min", "sum"),
        hours_present   =("Active_Min", "count"),
        on_hours        =("Active_Min", lambda x: (x > ACTIVE_MIN_THRESHOLD).sum()),
        mean_active_min =("Active_Min", "mean"),
    ).reset_index()
    monthly["YearMonth"]      = monthly["YearMonth"].astype(str)
    monthly["expected_hours"] = monthly["YearMonth"].apply(
        lambda ym: pd.Period(ym, freq="M").days_in_month * 24)
    monthly["coverage_pct"]   = (100 * monthly["hours_present"] /
                                  monthly["expected_hours"]).round(1)
    monthly["on_pct"]         = (100 * monthly["on_hours"] /
                                  monthly["hours_present"].replace(0, np.nan)).round(1)
    monthly["season"]         = monthly["YearMonth"].apply(
        lambda ym: get_season(int(ym.split("-")[1])))
    monthly["quality_flag"]   = monthly["coverage_pct"].apply(
        lambda p: "LOW_COVERAGE" if p < 80 else ("PARTIAL" if p < 95 else "OK"))
    return monthly


def analyse_seasonality(monthly):
    return (monthly.groupby("season")["total_active_min"]
            .agg(["mean", "std", "count"]).round(1).reset_index()
            .rename(columns={"mean": "avg_active_min",
                              "std": "std_active_min", "count": "n_months"}))


def analyse_outliers(monthly):
    mean = monthly["total_active_min"].mean()
    std  = monthly["total_active_min"].std()
    if std == 0:
        return pd.DataFrame()
    out = monthly[np.abs(monthly["total_active_min"] - mean) > 2 * std].copy()
    out["z_score"] = ((out["total_active_min"] - mean) / std).round(2)
    return out[["YearMonth", "total_active_min", "z_score", "season", "quality_flag"]]


def analyse_zero_stats(hourly):
    am = hourly["Active_Min"]
    return {
        "pct_zero"     : round(100 * (am == 0).mean(), 1),
        "pct_low"      : round(100 * ((am > 0) & (am <= 5)).mean(), 1),
        "pct_heavy"    : round(100 * (am > 30).mean(), 1),
        "mean_on_min"  : round(float(am[am > 0].mean()), 2) if (am > 0).any() else 0,
        "max_active_min": round(float(am.max()), 2),
    }


def analyse_env_quality(env_df):
    if env_df is None:
        return {"available": False}
    results = {"available": True}
    for col in ["internal_temperature", "internal_humidity",
                "external_temparature", "external_humidity"]:
        if col in env_df.columns:
            s = pd.to_numeric(env_df[col], errors="coerce")
            results[col] = {
                "missing_pct": round(100 * s.isna().mean(), 1),
                "mean": round(float(s.mean()), 2),
                "min" : round(float(s.min()), 2),
                "max" : round(float(s.max()), 2),
            }
    return results


# =============================================================================
#  REPORT PRINTER
# =============================================================================

SEP  = "=" * 72
SEP2 = "-" * 72


def print_report(house_id, appliance, coverage, gaps_df, off_df,
                 monthly, seasonality, outliers, zero_stats):

    print(f"\n{SEP}")
    print(f"  HOUSE {house_id}  |  {appliance}")
    print(SEP)

    print(f"\n  DATE RANGE  : {coverage['start'].date()} -> {coverage['end'].date()}"
          f"  ({coverage['total_months']} months)")
    print(f"  HOURS       : {coverage['actual_hours']:,} actual / "
          f"{coverage['expected_hours']:,} expected  ->  {coverage['coverage_pct']}%")
    print(f"  MISSING HRS : {coverage['missing_hours']:,}")

    print(f"\n  {SEP2}")
    print(f"  DEVICE ACTIVITY")
    print(f"  {SEP2}")
    print(f"  Hours OFF        : {zero_stats['pct_zero']}%")
    print(f"  Hours low (1-5m) : {zero_stats['pct_low']}%")
    print(f"  Hours heavy(>30m): {zero_stats['pct_heavy']}%")
    print(f"  Mean ON min/hr   : {zero_stats['mean_on_min']}")
    print(f"  Peak Active min  : {zero_stats['max_active_min']}")

    print(f"\n  {SEP2}")
    print(f"  TIMESTAMP GAPS  (> {GAP_FLAG_HOURS}h)")
    print(f"  {SEP2}")
    if gaps_df.empty:
        print("  No significant gaps detected.")
    else:
        print(f"  Total gaps  : {len(gaps_df)}")
        print(f"  Total lost  : {gaps_df['duration_h'].sum():.1f}h  "
              f"({gaps_df['duration_h'].sum()/24:.1f} days)")
        print(f"  Longest gap : {gaps_df['duration_h'].max():.1f}h")
        by_season = gaps_df.groupby("season")["duration_h"].agg(["count","sum"]).round(1)
        print(f"\n  By Season:")
        for s, r in by_season.iterrows():
            print(f"    {s:8s} : {int(r['count'])} gaps  |  {r['sum']:.1f}h lost")
        by_type = gaps_df.groupby("day_type")["duration_h"].agg(["count","sum"]).round(1)
        print(f"\n  By Day Type:")
        for dt, r in by_type.iterrows():
            print(f"    {dt:8s} : {int(r['count'])} gaps  |  {r['sum']:.1f}h lost")

    print(f"\n  {SEP2}")
    print(f"  CONSECUTIVE OFF-DAY STREAKS")
    print(f"  {SEP2}")
    if off_df.empty:
        print("  No full off-days detected.")
    else:
        print(f"  Total streaks : {len(off_df)}")
        print(f"  Total off days: {off_df['days_off'].sum()}")
        print(f"  Longest streak: {off_df['days_off'].max()} days")
        by_season = off_df.groupby("season")["days_off"].agg(["count","sum"])
        print(f"\n  By Season:")
        for s, r in by_season.iterrows():
            print(f"    {s:8s} : {int(r['count'])} streaks  |  {int(r['sum'])} days off")
        top = off_df.nlargest(3, "days_off")[["streak_start","streak_end","days_off","season"]]
        print(f"\n  Top 3 longest:")
        for _, r in top.iterrows():
            print(f"    {str(r['streak_start'].date())} -> {str(r['streak_end'].date())}"
                  f"  ({r['days_off']} days, {r['season']})")

    print(f"\n  {SEP2}")
    print(f"  MONTHLY CONSUMPTION  (Active Minutes)")
    print(f"  {SEP2}")
    ok_m  = (monthly["quality_flag"] == "OK").sum()
    low_m = (monthly["quality_flag"] == "LOW_COVERAGE").sum()
    print(f"  {len(monthly)} months total  |  {ok_m} OK  |  {low_m} LOW_COVERAGE")
    print(f"  Mean : {monthly['total_active_min'].mean():.0f} min/month")
    print(f"  Std  : {monthly['total_active_min'].std():.0f}")
    print(f"  Min  : {monthly['total_active_min'].min():.0f}   "
          f"Max: {monthly['total_active_min'].max():.0f}")
    print(f"\n  {'Month':<10} {'ActiveMin':>10} {'Cov%':>6} {'ON%':>6} "
          f"{'Season':<8} Flag")
    print(f"  {'-'*10} {'-'*10} {'-'*6} {'-'*6} {'-'*8} {'-'*14}")
    for _, r in monthly.iterrows():
        flag = "OK" if r["quality_flag"] == "OK" else (
               "PARTIAL" if r["quality_flag"] == "PARTIAL" else "LOW_COVERAGE")
        print(f"  {r['YearMonth']:<10} {r['total_active_min']:>10.0f} "
              f"{r['coverage_pct']:>5.1f}% {r['on_pct']:>5.1f}% "
              f"{r['season']:<8} {flag}")

    print(f"\n  {SEP2}")
    print(f"  SEASONALITY")
    print(f"  {SEP2}")
    for _, r in seasonality.iterrows():
        bar = "#" * min(int(r["avg_active_min"] / 60), 30)
        print(f"  {r['season']:8s} : {r['avg_active_min']:7.0f} avg min/month"
              f"  (+/-{r['std_active_min']:.0f})  {bar}")

    if not outliers.empty:
        print(f"\n  {SEP2}")
        print(f"  OUTLIER MONTHS  (>2 std from mean)")
        print(f"  {SEP2}")
        for _, r in outliers.iterrows():
            direction = "HIGH" if r["z_score"] > 0 else "LOW"
            print(f"  {r['YearMonth']}  {r['total_active_min']:.0f} min  "
                  f"z={r['z_score']}  {direction}  {r['season']}  [{r['quality_flag']}]")


def print_env_report(house_id, env_stats):
    print(f"\n  {SEP2}")
    print(f"  ENVIRONMENTAL DATA  --  House {house_id}")
    print(f"  {SEP2}")
    if not env_stats.get("available"):
        print("  No environmental data found.")
        return
    for col, stats in env_stats.items():
        if col == "available":
            continue
        label = col.replace("_", " ").title()
        print(f"  {label:<28} missing={stats['missing_pct']}%  "
              f"mean={stats['mean']}  min={stats['min']}  max={stats['max']}")


# =============================================================================
#  MAIN
# =============================================================================

def run_audit():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    houses = discover_houses(DATA_ROOT)
    if not houses:
        print(f"[ERROR] No House_XX folders found in: {DATA_ROOT}")
        return

    print(f"\n{SEP}")
    print(f"  PLEGMA DATA AUDIT")
    print(f"  Root   : {DATA_ROOT}")
    print(f"  Houses : {len(houses)}  ({', '.join(h.name for h in houses)})")
    print(SEP)

    summary_rows = []

    for house_dir in houses:
        house_id = house_dir.name

        # --- Open per-house TXT file and redirect stdout to Tee ---
        txt_path = OUTPUT_DIR / f"{house_id}_audit.txt"
        tee = Tee(txt_path)
        sys.stdout = tee

        print(f"\n{SEP}")
        print(f"  LOADING  {house_id}")
        print(SEP)

        raw = load_electric(house_dir)
        if raw is None:
            print(f"  [SKIP] No electric data found.")
            tee.close()
            continue

        env_df    = load_environmental(house_dir)
        env_stats = analyse_env_quality(env_df)
        print_env_report(house_id, env_stats)

        ts_col = next((c for c in raw.columns if "time" in c.lower()), None)
        if ts_col is None:
            print(f"  [SKIP] No timestamp column found.")
            tee.close()
            continue

        appliances = detect_appliances(raw)
        print(f"\n  Appliances detected: {list(appliances.keys())}")

        for canonical, col in appliances.items():
            print(f"\n  Processing {canonical} (column: '{col}') ...")

            try:
                hourly = to_hourly_active_min(raw, ts_col, col)
            except Exception as e:
                print(f"  [ERROR] {canonical}: {e}")
                continue

            if hourly is None or len(hourly) < 48:
                print(f"  [SKIP] Too few rows for {canonical}")
                continue

            coverage    = analyse_coverage(hourly)
            gaps_df     = analyse_gaps(hourly)
            off_df      = analyse_off_days(hourly)
            monthly     = analyse_monthly(hourly)
            seasonality = analyse_seasonality(monthly)
            outliers    = analyse_outliers(monthly)
            zero_stats  = analyse_zero_stats(hourly)

            print_report(house_id, canonical, coverage, gaps_df, off_df,
                         monthly, seasonality, outliers, zero_stats)

            tag = f"house_{house_id}_{canonical}"
            monthly.to_csv(OUTPUT_DIR / f"{tag}_monthly.csv", index=False)
            if not gaps_df.empty:
                gaps_df.to_csv(OUTPUT_DIR / f"{tag}_gaps.csv", index=False)
            if not off_df.empty:
                off_df.to_csv(OUTPUT_DIR / f"{tag}_offdays.csv", index=False)

            health = (
                "BAD"  if coverage["coverage_pct"] < 70 or
                          (monthly["quality_flag"] == "LOW_COVERAGE").mean() > 0.3
                else "WARN" if coverage["coverage_pct"] < 90 or len(gaps_df) > 10
                else "OK"
            )

            summary_rows.append({
                "house"          : house_id,
                "appliance"      : canonical,
                "start"          : coverage["start"].date(),
                "end"            : coverage["end"].date(),
                "total_months"   : coverage["total_months"],
                "coverage_pct"   : coverage["coverage_pct"],
                "missing_hours"  : coverage["missing_hours"],
                "n_gaps"         : len(gaps_df),
                "total_gap_hours": round(gaps_df["duration_h"].sum(), 1) if not gaps_df.empty else 0,
                "n_off_streaks"  : len(off_df),
                "total_off_days" : int(off_df["days_off"].sum()) if not off_df.empty else 0,
                "pct_hours_off"  : zero_stats["pct_zero"],
                "mean_on_min_hr" : zero_stats["mean_on_min"],
                "ok_months"      : int((monthly["quality_flag"] == "OK").sum()),
                "low_cov_months" : int((monthly["quality_flag"] == "LOW_COVERAGE").sum()),
                "outlier_months" : len(outliers),
                "health"         : health,
            })

        print(f"\n  Report saved -> {txt_path.name}")
        tee.close()

    # --- Summary (back to normal stdout) ---
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(OUTPUT_DIR / "audit_summary.csv", index=False)

        print(f"\n\n{SEP}")
        print(f"  OVERALL SUMMARY")
        print(SEP)
        print(f"\n  {'House':<12} {'Appliance':<14} {'Months':>7} {'Cov%':>6} "
              f"{'Gaps':>5} {'OffDays':>8} {'OKMths':>7} {'Health'}")
        print(f"  {'-'*12} {'-'*14} {'-'*7} {'-'*6} {'-'*5} {'-'*8} {'-'*7} {'-'*6}")
        for _, r in summary_df.iterrows():
            print(f"  {str(r['house']):<12} {r['appliance']:<14} "
                  f"{r['total_months']:>7.1f} {r['coverage_pct']:>5.1f}% "
                  f"{r['n_gaps']:>5} {r['total_off_days']:>8} "
                  f"{r['ok_months']:>7}  {r['health']}")

        print(f"\n  All files saved to: {OUTPUT_DIR.resolve()}")
    else:
        print("\n[ERROR] No results produced. Check DATA_ROOT path.")


if __name__ == "__main__":
    run_audit()
