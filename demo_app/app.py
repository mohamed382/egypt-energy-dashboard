"""
=============================================================================
  Egyptian Home Energy Dashboard — Flask Backend
  Single upload zone: user uploads all monthly CSVs from one house folder.
  Auto-detects appliances from column names + metadata CSV.
  Models:
    FRIDGE, WASHING_MACHINE  → LODO zero-shot (trained on other datasets)
    WATER_HEATER, AC         → house-split (internally tested on PLEGMA)
=============================================================================
"""
import os, io, json, pickle, warnings, traceback
import numpy as np
import pandas as pd
from pathlib import Path
from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]  = None
app.config["MAX_FORM_MEMORY_SIZE"] = None
app.config["MAX_FORM_PARTS"]       = None

# =============================================================================
#  PATHS
# =============================================================================
BASE      = Path(r"W:\Projects\Grad Project")
LODO_DIR  = BASE / "weekly_results" / "lodo"   / "models"
HOUSE_DIR = BASE / "weekly_results" / "houses" / "models"

# Model loading priority per appliance
MODEL_PRIORITY = {
    "FRIDGE":          [(LODO_DIR,  "FRIDGE_lodo_PLEGMA.pkl",              "zero_shot")],
    "WASHING_MACHINE": [(LODO_DIR,  "WASHING_MACHINE_lodo_PLEGMA.pkl",     "zero_shot")],
    "WATER_HEATER":    [(HOUSE_DIR, "WATER_HEATER_weekly_house_split.pkl",  "internal")],
    "AC":              [(HOUSE_DIR, "AC_weekly_house_split.pkl",            "internal")],
}

# Which appliances are zero-shot vs internal (for display)
ZERO_SHOT_APS = {"FRIDGE", "WASHING_MACHINE"}
INTERNAL_APS  = {"WATER_HEATER", "AC"}

# =============================================================================
#  MLP
# =============================================================================
class ApplianceMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        prev = input_dim
        for h in [128, 64, 32]:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.3)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x).squeeze(-1)

# =============================================================================
#  LOAD MODELS
# =============================================================================
MODELS = {}

def load_model(appliance):
    for d, fname, label in MODEL_PRIORITY.get(appliance, []):
        p = d / fname
        if p.exists():
            with open(p, "rb") as f:
                art = pickle.load(f)
            art["_label"] = label
            art["_fname"] = fname
            print(f"  {appliance}: loaded {fname} [{label}]")
            return art
    print(f"  {appliance}: NOT FOUND")
    return None

for ap in ["FRIDGE", "WASHING_MACHINE", "WATER_HEATER", "AC"]:
    MODELS[ap] = load_model(ap)

# =============================================================================
#  PREPROCESSING CONSTANTS (exact copy from weekly_preprocessing_plegma.py)
# =============================================================================
CANONICAL_NAMES = {
    "ac_1": "AC", "ac_2": "AC", "ac_3": "AC",
    "fridge": "FRIDGE", "fridge_1": "FRIDGE", "fridge_2": "FRIDGE",
    "boiler": "WATER_HEATER", "washing_machine": "WASHING_MACHINE",
}
SKIP_COLS     = {"dishwasher", "kettle"}
NON_AP_COLS   = {"timestamp", "v", "a", "p_agg", "issues"}
THRESHOLDS_W  = {"FRIDGE": 10, "WASHING_MACHINE": 50, "WATER_HEATER": 50, "AC": 50}
SAMPLE_SEC    = 10
MIN_DAYS      = 5
SEASONS       = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}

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
#  PREPROCESSING — exact match to weekly_preprocessing_plegma.py
# =============================================================================
def to_hourly(raw, col, threshold_w):
    work = raw[["timestamp", col]].copy()
    work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0).clip(lower=0)
    work = work.set_index("timestamp")
    kwh_h    = (work[col] * SAMPLE_SEC / 3_600_000).resample("h").sum()
    active_h = (work[col] > threshold_w).resample("h").sum() * (SAMPLE_SEC / 60)
    return pd.DataFrame({"kwh": kwh_h, "active_min": active_h}).reset_index()

def to_weekly(hourly, appliance, house_id="uploaded_house"):
    h = hourly.copy()
    h["timestamp"] = pd.to_datetime(h["timestamp"])
    h["iso_year"]  = h["timestamp"].dt.isocalendar().year.astype(int)
    h["iso_week"]  = h["timestamp"].dt.isocalendar().week.astype(int)
    h["weekday"]   = h["timestamp"].dt.weekday
    h["month"]     = h["timestamp"].dt.month
    h["hour"]      = h["timestamp"].dt.hour

    rows = []
    for (yr, wk), grp in h.groupby(["iso_year", "iso_week"]):
        days = grp["timestamp"].dt.normalize().unique()
        if len(days) < MIN_DAYS:
            continue
        month      = int(grp["month"].mode()[0])
        season     = SEASONS[month]
        clim       = GREEK_CLIMATE[month]
        kwh_total  = float(grp["kwh"].sum())
        amin_total = float(grp["active_min"].sum())
        n_wd  = int((grp["weekday"] < 5).groupby(grp["timestamp"].dt.normalize()).any().sum())
        n_we  = int((grp["weekday"] >= 5).groupby(grp["timestamp"].dt.normalize()).any().sum())
        on    = grp[grp["active_min"] > 0]
        n_act = int(grp.groupby(grp["timestamp"].dt.normalize())["active_min"].sum().gt(0).sum())
        peak_h = int(grp.groupby("hour")["active_min"].sum().idxmax()) if len(on) > 0 else -1
        tot_am = float(grp["active_min"].sum())
        we_am  = float(grp[grp["weekday"] >= 5]["active_min"].sum())
        rows.append({
            "house_id":          house_id,
            "appliance":         appliance,
            "iso_year":          int(yr),
            "iso_week":          int(wk),
            "week_start":        str(days.min().date()),
            "week_end":          str(days.max().date()),
            "month":             month,
            "season":            season,
            "is_summer":         1 if season == 2 else 0,
            "is_winter":         1 if season == 0 else 0,
            "n_days_present":    len(days),
            "n_weekdays":        n_wd,
            "n_weekends":        n_we,
            "kwh_total":         round(kwh_total, 4),
            "active_min_total":  round(amin_total, 2),
            "is_device_off":     1 if kwh_total == 0 else 0,
            "ext_temp_mean":     clim["mean"],
            "ext_temp_max":      clim["max"],
            "ext_temp_min":      clim["min"],
            "ext_temp_std":      (clim["max"] - clim["min"]) / 4.0,
            "int_temp_mean":     clim["mean"] + 3.0,
            "ext_hum_mean":      float(clim["hum"]),
            "n_active_days":     n_act,
            "n_off_days":        len(days) - n_act,
            "peak_hour":         peak_h,
            "weekend_ratio":     round(we_am / tot_am, 4) if tot_am > 0 else 0.0,
            "avg_daily_amin_on": round(on["active_min"].sum() / n_act, 2) if n_act > 0 else 0.0,
        })

    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows).sort_values(["iso_year", "iso_week"]).reset_index(drop=True)
    v, n = res["kwh_total"].values, len(res)
    res["kwh_lag1w"]        = [v[i-1]  if i >= 1  else np.nan for i in range(n)]
    res["kwh_lag2w"]        = [v[i-2]  if i >= 2  else np.nan for i in range(n)]
    res["kwh_lag4w"]        = [v[i-4]  if i >= 4  else np.nan for i in range(n)]
    res["kwh_roll4_mean"]   = [float(np.mean(v[max(0, i-3):i+1])) for i in range(n)]
    res["kwh_roll4_std"]    = [float(np.std(v[max(0, i-3):i+1])) if i >= 3 else np.nan for i in range(n)]
    res["kwh_same_week_ly"] = [v[i-52] if i >= 52 else np.nan for i in range(n)]
    res["house_mean_cons"]  = float(res["kwh_total"].mean())
    return res

def parse_metadata(files_by_name):
    """Extract threshold overrides from appliances_metadata.csv if present."""
    meta = {}
    for fname, content in files_by_name.items():
        if "metadata" in fname.lower():
            try:
                df = pd.read_csv(io.StringIO(content))
                df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
                name_col = next((c for c in df.columns if "appliance" in c or "name" in c), df.columns[0])
                for _, row in df.iterrows():
                    app = str(row[name_col]).strip().lower()
                    thresh = float(row.get("threshold_[w]", row.get("threshold", 0)) or 0)
                    meta[app] = thresh
            except Exception:
                pass
    return meta

def preprocess_all_appliances(files_by_name, file_contents):
    """
    Given dict of {filename: text_content}, detect all appliances,
    preprocess each, return {appliance: weekly_df}.
    """
    # Concatenate all monthly CSVs (skip metadata)
    parts = []
    for fname, content in zip(files_by_name, file_contents):
        if "metadata" in fname.lower():
            continue
        try:
            df = pd.read_csv(io.StringIO(content), low_memory=False)
            df.columns = [c.strip().lower() for c in df.columns]
            parts.append(df)
        except Exception as e:
            print(f"  [WARN] Could not parse {fname}: {e}")

    if not parts:
        return {}, "No readable CSV files found"

    raw = pd.concat(parts, ignore_index=True)
    raw["timestamp"] = pd.to_datetime(
        raw.get("timestamp", raw.get("time", pd.Series(dtype=str))),
        errors="coerce")
    raw = raw.dropna(subset=["timestamp"]).drop_duplicates(
        subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Parse metadata for threshold overrides
    meta_thresholds = {}
    for fname, content in zip(files_by_name, file_contents):
        if "metadata" in fname.lower():
            try:
                df = pd.read_csv(io.StringIO(content))
                df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
                name_col = next((c for c in df.columns if "appliance" in c or "name" in c), df.columns[0])
                for _, row in df.iterrows():
                    app = str(row[name_col]).strip().lower()
                    thresh = float(row.get("threshold_[w]", row.get("threshold", 0)) or 0)
                    if thresh > 0:
                        meta_thresholds[app] = thresh
            except Exception:
                pass

    # Detect appliance columns
    ap_cols_raw = [c for c in raw.columns
                   if c not in NON_AP_COLS and c not in SKIP_COLS]
    canon_groups = {}
    for col in ap_cols_raw:
        canon = CANONICAL_NAMES.get(col.lower())
        if canon:
            canon_groups.setdefault(canon, []).append(col)

    if not canon_groups:
        return {}, "No recognised appliance columns found in uploaded CSVs"

    results = {}
    for canon, cols in canon_groups.items():
        thresh_default = THRESHOLDS_W.get(canon, 10)
        channel_wklys = []
        for col in cols:
            col_thresh = meta_thresholds.get(col.lower(), thresh_default)
            hourly = to_hourly(raw, col, col_thresh)
            wkly   = to_weekly(hourly, canon)
            if len(wkly) >= 4:   # relaxed minimum for single-house upload
                channel_wklys.append(wkly)

        if not channel_wklys:
            print(f"  [SKIP] {canon}: not enough weeks")
            continue

        if len(channel_wklys) == 1:
            final = channel_wklys[0]
        else:
            # Multi-channel: average (e.g. ac_1 + ac_2)
            base = channel_wklys[0].copy()
            kwh_avg  = pd.concat([w.set_index(["iso_year","iso_week"])["kwh_total"]
                                   for w in channel_wklys], axis=1).mean(axis=1)
            amin_avg = pd.concat([w.set_index(["iso_year","iso_week"])["active_min_total"]
                                   for w in channel_wklys], axis=1).mean(axis=1)
            final = base.set_index(["iso_year","iso_week"])
            final["kwh_total"]       = kwh_avg
            final["active_min_total"] = amin_avg
            final["is_device_off"]   = (kwh_avg == 0).astype(int)
            final = final.reset_index()
            # Recompute lag features
            v, n = final["kwh_total"].values, len(final)
            final["kwh_lag1w"]        = [v[i-1]  if i >= 1  else np.nan for i in range(n)]
            final["kwh_lag2w"]        = [v[i-2]  if i >= 2  else np.nan for i in range(n)]
            final["kwh_lag4w"]        = [v[i-4]  if i >= 4  else np.nan for i in range(n)]
            final["kwh_roll4_mean"]   = [float(np.mean(v[max(0,i-3):i+1])) for i in range(n)]
            final["kwh_roll4_std"]    = [float(np.std(v[max(0,i-3):i+1])) if i >= 3 else np.nan for i in range(n)]
            final["kwh_same_week_ly"] = [v[i-52] if i >= 52 else np.nan for i in range(n)]
            final["house_mean_cons"]  = float(final["kwh_total"].mean())

        results[canon] = final
        print(f"  Detected {canon}: {len(final)} weeks, mean {final['kwh_total'].mean():.3f} kWh/wk")

    return results, None

# =============================================================================
#  PREDICT
# =============================================================================
def predict_kwh(artifact, df):
    if artifact is None:
        return None, None, None
    feat_cols = artifact["feat_cols"]
    scaler    = artifact["scaler"]
    df = df.copy()
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0
    X  = df[feat_cols].fillna(0).values.astype(np.float32)
    Xs = scaler.transform(X)
    algo = artifact.get("algo", "lgbm")

    if algo == "MLP":
        m = artifact["model"]; m.eval()
        with torch.no_grad():
            preds = np.clip(m(torch.tensor(Xs, dtype=torch.float32)).numpy(), 0, None)
        return preds, None, None

    elif algo == "TwoStage-LGBM":
        clf = artifact.get("clf")
        rp  = np.clip(artifact["reg"].predict(Xs), 0, None)
        if clf is None:
            return rp, None, None
        prob      = clf.predict_proba(Xs)[:, 1]
        on_labels = (prob >= 0.5).astype(int)
        final     = np.where(on_labels, rp, 0.0)
        return final, on_labels, prob

    elif "model" in artifact:
        return np.clip(artifact["model"].predict(Xs), 0, None), None, None
    elif "reg" in artifact:
        return np.clip(artifact["reg"].predict(Xs), 0, None), None, None

    return None, None, None

# =============================================================================
#  METRICS  (W30 uses max(actual, 0.1) per report spec)
# =============================================================================
ON_THRESH = 0.125  # kWh/week — from report

def regression_metrics(actual, predicted):
    a = np.array(actual,    dtype=float)
    p = np.clip(np.array(predicted, dtype=float), 0, None)
    n = len(a)
    if n == 0:
        return {"w30": 0.0, "mae": 0.0, "rmse": 0.0, "r2": 0.0, "n": 0}
    denom = np.maximum(a, 0.1)
    w30   = float(np.mean(np.abs(a - p) / denom <= 0.30) * 100)
    mae   = float(np.mean(np.abs(a - p)))
    rmse  = float(np.sqrt(np.mean((a - p) ** 2)))
    mask  = a > 0
    ss_res = np.sum((a[mask] - p[mask]) ** 2)
    ss_tot = np.sum((a[mask] - np.mean(a[mask])) ** 2)
    r2    = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"w30": round(w30,1), "mae": round(mae,4),
            "rmse": round(rmse,4), "r2": round(r2,4), "n": n}

def classification_metrics(actual_kwh, on_labels, on_prob=None):
    actual_on = (np.array(actual_kwh, dtype=float) > ON_THRESH).astype(int)
    pred_on   = np.array(on_labels, dtype=int)
    n = len(actual_on)
    if n == 0:
        return {}
    tp = int(np.sum((actual_on==1) & (pred_on==1)))
    tn = int(np.sum((actual_on==0) & (pred_on==0)))
    fp = int(np.sum((actual_on==0) & (pred_on==1)))
    fn = int(np.sum((actual_on==1) & (pred_on==0)))
    acc       = round((tp+tn)/n*100, 1)
    precision = round(tp/(tp+fp)*100, 1) if (tp+fp) > 0 else 0.0
    recall    = round(tp/(tp+fn)*100, 1) if (tp+fn) > 0 else 0.0
    f1        = round(2*precision*recall/(precision+recall), 1) if (precision+recall) > 0 else 0.0
    spec      = round(tn/(tn+fp)*100, 1) if (tn+fp) > 0 else 0.0
    result = {"acc": acc, "precision": precision, "recall": recall, "f1": f1,
              "specificity": spec, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
              "n_on": int(actual_on.sum()), "n_off": int((1-actual_on).sum())}
    if on_prob is not None:
        prob = np.array(on_prob, dtype=float)
        pos = prob[actual_on==1]; neg = prob[actual_on==0]
        if len(pos) > 0 and len(neg) > 0:
            result["auc"] = round(float(np.mean([np.mean(p > neg) for p in pos])), 4)
    return result

# =============================================================================
#  EGYPTIAN TARIFF
# =============================================================================
TARIFF      = [(0,50,68),(51,100,78),(101,200,95),(201,350,155),(351,650,195)]
TIER_NAMES  = ["Tier 1 (0-50 kWh)","Tier 2 (51-100 kWh)","Tier 3 (101-200 kWh)",
               "Tier 4 (201-350 kWh)","Tier 5 (351-650 kWh)","High Rate (>650 kWh)"]
TIER_LIMITS = [50, 100, 200, 350, 650]
TIER_COLORS = ["#2ecc71","#27ae60","#f39c12","#e67e22","#e74c3c","#8e44ad"]
EG_BENCHMARKS = {"FRIDGE":30.0,"WASHING_MACHINE":20.0,"WATER_HEATER":25.0,"AC":40.0}

def calc_cost(kwh):
    if kwh <= 0: return 0.0
    if kwh <= 650:
        cost, rem = 0.0, kwh
        for lo, hi, rate in TARIFF:
            used = min(rem, hi-lo+1)
            cost += used * rate; rem -= used
            if rem <= 0: break
        return cost / 100.0
    return (kwh*210.0/100.0) if kwh <= 1000 else (1000*210 + (kwh-1000)*258) / 100.0

def get_tier(kwh):
    for i, lim in enumerate(TIER_LIMITS):
        if kwh <= lim: return i
    return 5

# =============================================================================
#  CORE ANALYSIS
# =============================================================================
AP_ORDER = ["FRIDGE", "WASHING_MACHINE", "WATER_HEATER", "AC"]
AP_META  = {
    "FRIDGE":          {"icon":"🧊","label":"Fridge",          "color":"rgba(52,152,219,0.8)"},
    "WASHING_MACHINE": {"icon":"🫧","label":"Washing Machine",  "color":"rgba(230,126,34,0.8)"},
    "WATER_HEATER":    {"icon":"🚿","label":"Water Heater",     "color":"rgba(231,76,60,0.8)"},
    "AC":              {"icon":"❄️","label":"Air Conditioner",  "color":"rgba(46,204,113,0.8)"},
}

def analyze_house(weekly_dfs, house_name, metrics_per_ap=None):
    all_weeks = sorted(set.union(*[set(zip(df["iso_year"],df["iso_week"])) for df in weekly_dfs.values()]))
    weekly_rows = []
    for yr, wk in all_weeks:
        row = {"iso_year": yr, "iso_week": wk, "total_kwh": 0.0}
        for ap, df in weekly_dfs.items():
            m = (df["iso_year"]==yr) & (df["iso_week"]==wk)
            if m.any():
                kwh  = float(df.loc[m, "kwh_total"].values[0])
                pred = float(df.loc[m, "predicted_kwh"].values[0])
                row[f"{ap}_kwh"]  = round(kwh,  3)
                row[f"{ap}_pred"] = round(pred, 3)
                for col in [f"{ap}_on_label", f"{ap}_on_prob"]:
                    if col in df.columns:
                        row[col] = df.loc[m, col].values[0]
                row["total_kwh"] += kwh
                if "week_start" not in row and "week_start" in df.columns:
                    row["week_start"] = df.loc[m, "week_start"].values[0]
        row["total_kwh"] = round(row["total_kwh"], 3)
        weekly_rows.append(row)

    wdf = pd.DataFrame(weekly_rows)
    if "week_start" in wdf.columns:
        wdf["yearmonth"] = pd.to_datetime(wdf["week_start"], errors="coerce").dt.to_period("M").astype(str)
        wdf["month"]     = pd.to_datetime(wdf["week_start"], errors="coerce").dt.month
    else:
        wdf["yearmonth"] = wdf["iso_year"].astype(str) + "-W" + ((wdf["iso_week"]-1)//4+1).astype(str).str.zfill(2)
        wdf["month"]     = ((wdf["iso_week"]-1)//4 % 12) + 1

    monthly = []
    for ym, grp in wdf.groupby("yearmonth"):
        total  = float(grp["total_kwh"].sum())
        cost   = calc_cost(total)
        tier   = get_tier(total)
        nlim   = TIER_LIMITS[tier] if tier < 5 else 9999
        hdroom = max(0, nlim - total) if tier < 5 else 0
        m_row  = {
            "yearmonth":   ym,
            "month":       int(grp["month"].mode()[0]) if "month" in grp.columns else 0,
            "weeks":       len(grp),
            "total_kwh":   round(total, 2),
            "cost_egp":    round(cost, 2),
            "tier_idx":    tier,
            "tier_name":   TIER_NAMES[tier],
            "tier_color":  TIER_COLORS[tier],
            "headroom_kwh":round(hdroom, 1),
            "at_risk":     bool(hdroom < nlim*0.15) if tier < 5 else False,
        }
        for ap in weekly_dfs:
            col = f"{ap}_kwh"
            if col in grp.columns:
                m_row[f"{ap}_kwh"] = round(float(grp[col].sum()), 2)
        monthly.append(m_row)

    mdf = pd.DataFrame(monthly)
    avg_kwh  = float(mdf["total_kwh"].mean())
    avg_cost = float(mdf["cost_egp"].mean())
    peak_row = mdf.loc[mdf["total_kwh"].idxmax()]
    cur_tier = get_tier(avg_kwh)

    ap_monthly = {}
    for ap in weekly_dfs:
        col = f"{ap}_kwh"
        if col in mdf.columns:
            ap_monthly[ap] = round(float(mdf[col].mean()), 1)

    sm  = mdf[mdf["month"].isin([6,7,8,9])]
    wm2 = mdf[mdf["month"].isin([12,1,2,3])]
    seasonal = {}
    if len(sm) > 0 and len(wm2) > 0:
        seasonal = {
            "summer_kwh":  round(float(sm["total_kwh"].mean()), 1),
            "summer_cost": round(float(sm["cost_egp"].mean()), 2),
            "winter_kwh":  round(float(wm2["total_kwh"].mean()), 1),
            "winter_cost": round(float(wm2["cost_egp"].mean()), 2),
            "diff_kwh":    round(float(sm["total_kwh"].mean()) - float(wm2["total_kwh"].mean()), 1),
        }

    # Per-appliance weekly data for frontend sections
    ap_weekly = {}
    for ap, df in weekly_dfs.items():
        ap_weekly[ap] = df[["iso_year","iso_week","week_start","kwh_total","predicted_kwh"] +
                           [c for c in df.columns if c in [f"{ap}_on_label", f"{ap}_on_prob",
                            "on_label","on_prob"]]].fillna(0).to_dict("records")

    return {
        "house_name":  house_name,
        "n_weeks":     len(wdf),
        "n_months":    len(mdf),
        "avg_kwh":     round(avg_kwh, 1),
        "avg_cost":    round(avg_cost, 2),
        "peak_kwh":    round(float(peak_row["total_kwh"]), 1),
        "peak_cost":   round(float(peak_row["cost_egp"]), 2),
        "peak_month":  str(peak_row["yearmonth"]),
        "tier_idx":    cur_tier,
        "tier_name":   TIER_NAMES[cur_tier],
        "tier_color":  TIER_COLORS[cur_tier],
        "headroom_kwh":round(TIER_LIMITS[cur_tier]-avg_kwh,1) if cur_tier<5 else 0,
        "seasonal":    seasonal,
        "ap_monthly":  ap_monthly,
        "benchmarks":  EG_BENCHMARKS,
        "weekly":      wdf.fillna(0).to_dict("records"),
        "monthly":     mdf.fillna(0).to_dict("records"),
        "ap_weekly":   ap_weekly,
        "metrics":     metrics_per_ap or {},
        "ap_meta":     {ap: {"is_zero_shot": ap in ZERO_SHOT_APS,
                              "model_label": (MODELS.get(ap) or {}).get("_label","unknown"),
                              "model_file":  (MODELS.get(ap) or {}).get("_fname","not loaded"),
                              **AP_META.get(ap,{})}
                        for ap in weekly_dfs},
    }

# =============================================================================
#  ERROR HANDLERS
# =============================================================================
@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "Upload rejected (413). Check server file size settings."}), 413

@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": str(e)}), 400

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Server error: " + str(e)}), 500

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405

# =============================================================================
#  ROUTES
# =============================================================================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/analyze", methods=["POST"])
def analyze():
    house     = request.form.get("house_name", "My House")
    file_list = request.files.getlist("files")
    file_list = [f for f in file_list if f and f.filename != ""]
    if not file_list:
        return jsonify({"error": "No files uploaded"}), 400

    # Read all files
    files_by_name = []
    file_contents = []
    for f in file_list:
        raw_bytes = f.read()
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                text = raw_bytes.decode(enc)
                files_by_name.append(f.filename)
                file_contents.append(text)
                break
            except Exception:
                continue

    try:
        weekly_dfs, err = preprocess_all_appliances(files_by_name, file_contents)
        if err:
            return jsonify({"error": err}), 400

        metrics_per_ap = {}
        for ap, df in weekly_dfs.items():
            art = MODELS.get(ap)
            if art:
                preds, on_labels, on_prob = predict_kwh(art, df)
                df["predicted_kwh"] = preds if preds is not None else df["kwh_total"].values
                if on_labels is not None:
                    df[f"{ap}_on_label"] = on_labels
                if on_prob is not None:
                    df[f"{ap}_on_prob"]  = on_prob
                actual    = df["kwh_total"].values
                predicted = df["predicted_kwh"].values
                reg_m = regression_metrics(actual, predicted)
                clf_m = {}
                if on_labels is not None:
                    clf_m = classification_metrics(actual, on_labels, on_prob)
                metrics_per_ap[ap] = {"regression": reg_m, "classification": clf_m}
            else:
                df["predicted_kwh"] = df["kwh_total"].values
            weekly_dfs[ap] = df

        analysis = analyze_house(weekly_dfs, house, metrics_per_ap)
        return jsonify({"success": True, "data": analysis})

    except Exception as e:
        return jsonify({"error": str(e), "detail": traceback.format_exc()}), 500


@app.route("/api/recommendations", methods=["POST"])
def recommendations():
    try:
        body = request.get_json(force=True)
        
        # Use rich_prompt if frontend sent it (new behaviour),
        # otherwise fall back to the old summary-based prompt
        rich_prompt = body.get("rich_prompt")
        
        if rich_prompt:
            user_content = rich_prompt
        else:
            # Legacy fallback
            user_content = f"""
Analyze this Egyptian household energy data and return exactly 4 sections as JSON.
House: {body.get('house_name')}
Avg monthly: {body.get('avg_kwh')} kWh, {body.get('avg_cost')} EGP
Tier: {body.get('tier_name')}, headroom: {body.get('headroom_kwh')} kWh
Peak: {body.get('peak_month')} at {body.get('peak_kwh')} kWh
Appliances avg monthly kWh: {body.get('ap_monthly', {})}

Return JSON only:
{{"sections": [{{"title": "...", "body": "..."}}, ...]}}
"""
        
        import anthropic
        client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
        
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1500,
            system="You are an expert Egyptian household energy consultant. Always respond with valid JSON only — no markdown, no preamble, no backticks.",
            messages=[{"role": "user", "content": user_content}]
        )
        
        raw = message.content[0].text.strip()
        # Strip any accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()
        
        import json
        result = json.loads(raw)
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    avg_kwh   = data.get("avg_kwh", 0)
    avg_cost  = data.get("avg_cost", 0)
    tier_name = data.get("tier_name", "")
    headroom  = data.get("headroom_kwh", 0)
    tier_idx  = data.get("tier_idx", 0)
    peak_kwh  = data.get("peak_kwh", 0)
    peak_month= data.get("peak_month", "")
    ap_monthly= data.get("ap_monthly", {})
    n_months  = data.get("n_months", 0)
    at_risk   = headroom > 0 and headroom < 15
    tier_rates= [68,78,95,155,195,210]
    cur_rate  = tier_rates[min(tier_idx,5)]

    fridge_kwh = ap_monthly.get("FRIDGE", 0)
    wm_kwh     = ap_monthly.get("WASHING_MACHINE", 0)
    wh_kwh     = ap_monthly.get("WATER_HEATER", 0)
    ac_kwh     = ap_monthly.get("AC", 0)

    prompt = f"""You are an Egyptian energy efficiency advisor. Analyse this household and give 3 direct recommendations as JSON.

DATA ({n_months} months): avg {avg_kwh} kWh/month, {avg_cost} EGP/month, {tier_name} at {cur_rate} piasters/kWh.
Headroom: {headroom} kWh {"(CRITICAL)" if at_risk else ""}. Peak: {peak_kwh} kWh in {peak_month}.
Appliances: Fridge {fridge_kwh} kWh (benchmark ~30), WM {wm_kwh} kWh (benchmark ~20), Water Heater {wh_kwh} kWh, AC {ac_kwh} kWh.

Return ONLY valid JSON, no markdown:
{{"sections":[{{"title":"Consumption Overview","body":"..."}},{{"title":"Key Action Now","body":"..."}},{{"title":"Monthly Saving Tip","body":"..."}}]}}
Rules: use actual numbers, 2-3 sentences per section, no mention of Greece."""

    try:
        api_key = os.environ.get("ANTHROPIC_API_KEY","")
        if api_key:
            payload = json.dumps({"model":"claude-sonnet-4-6","max_tokens":500,
                                  "messages":[{"role":"user","content":prompt}]}).encode()
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages", data=payload,
                headers={"Content-Type":"application/json","x-api-key":api_key,
                         "anthropic-version":"2023-06-01"}, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                result = json.loads(resp.read())
            text   = result["content"][0]["text"].strip().replace("```json","").replace("```","")
            return jsonify(json.loads(text))
    except Exception:
        pass

    # Rule-based fallback
    overview = (f"Your household uses {avg_kwh} kWh/month across all appliances, "
                f"costing {avg_cost} EGP at {cur_rate} piasters/kWh ({tier_name}). "
                f"{'You are close to crossing into the next tariff tier.' if at_risk else 'Consumption is within the current tier.'}")
    if at_risk:
        action = (f"You are only {headroom:.0f} kWh from the next tier — reduce usage now. "
                  f"Shift washing machine cycles to off-peak hours and set AC to 24°C instead of 20°C.")
    elif fridge_kwh > 33:
        action = (f"Your fridge uses {fridge_kwh} kWh/month, above the ~30 kWh benchmark. "
                  f"Raise fridge temperature by 2°C and check door seals to save 15-20%.")
    elif ac_kwh > 50:
        action = (f"Your AC uses {ac_kwh} kWh/month — the largest load. "
                  f"Raising the setpoint from 20°C to 24°C can cut AC consumption by 30%.")
    else:
        action = ("All appliances are running within normal ranges. "
                  "Monitor AC usage in summer months as it can add 80-150 kWh/month.")
    saving = (f"Using a timer on the water heater to heat only during off-peak hours saves ~8 kWh/month. "
              f"Combined with reducing washing cycles by 2 per week, you could save up to {round(avg_cost*0.12,1)} EGP/month.")
    return jsonify({"sections":[
        {"title":"Consumption Overview","body":overview},
        {"title":"Key Action Now","body":action},
        {"title":"Monthly Saving Tip","body":saving},
    ]})


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  Egyptian Home Energy Dashboard")
    print("  http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
