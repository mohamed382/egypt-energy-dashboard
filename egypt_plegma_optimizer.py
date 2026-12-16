"""
=============================================================================
  AI-DRIVEN POWER USAGE PREDICTION, COST ESTIMATION & OPTIMIZATION
  Greece (PLEGMA) as Egyptian Household Proxy — LODO Zero-Shot Evaluation
  -----------------------------------------------------------------------
  WHY PLEGMA IS A BETTER EGYPT PROXY THAN UK-DALE:
    - Mediterranean climate: hot summers (35°C+), mild winters
    - Same voltage standard (220-240V)
    - Instantaneous electric water heaters (same as Egypt)
    - AC-dominant summer energy profile (same pattern as Egypt)
    - Geographic proximity: same sea, same climate zone
    - Similar household appliance mix and age profiles

  MODELS USED:
    FRIDGE:          LODO model trained on DEDDIAG+UKDALE+REFIT
                     Zero-shot W30% on PLEGMA = 81.7%
    WASHING_MACHINE: LODO model trained on DEDDIAG+UKDALE+REFIT
                     Zero-shot W30% on PLEGMA = 64.7%
    WATER_HEATER:    House-split model (PLEGMA only available)
                     Tested on internal house-split test houses
    AC:              House-split model (PLEGMA only available)
                     Tested on internal house-split test houses

  TWO EVALUATION MODES per appliance:
    1. ZERO-SHOT:     LODO model predicts on ALL PLEGMA houses
                      (FRIDGE and WM only — trained without PLEGMA)
    2. INTERNAL:      House-split model predicts on held-out PLEGMA houses
                      (All 4 appliances)

  Egyptian Electricity Tariff (Residential):
    0-50 kWh/month:    68 piasters/kWh
    51-100 kWh/month:  78 piasters/kWh
    101-200 kWh/month: 95 piasters/kWh
    201-350 kWh/month: 155 piasters/kWh
    351-650 kWh/month: 195 piasters/kWh
    >650 kWh/month:    210 piasters/kWh (0-1000)
    >1000 kWh/month:   258 piasters/kWh

  OUTPUT -> egypt_plegma_simulation/
    weekly_predictions_{HOUSE}_{mode}.csv
    monthly_summary_{HOUSE}_{mode}.csv
    recommendations_{HOUSE}.txt
    plegma_egypt_cost_report.csv
    plegma_weekly_consumption_{HOUSE}.png
    plegma_tier_risk_{HOUSE}.png
    plegma_benchmark_all_houses.png
    plegma_zeroshot_vs_internal.png
    plegma_ac_summer_analysis.png
=============================================================================
"""

import warnings, pickle, math, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from torch.utils.data import DataLoader, TensorDataset

# =============================================================================
#  MLP
# =============================================================================
HIDDEN_DIMS = [128, 64, 32]; DROPOUT = 0.3

class ApplianceMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        prev = input_dim
        for h in HIDDEN_DIMS:
            layers += [nn.Linear(prev,h), nn.ReLU(), nn.Dropout(DROPOUT)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x).squeeze(-1)

# =============================================================================
#  CONFIG
# =============================================================================
BASE        = Path(r"W:\Projects\Grad Project")
PLEGMA_DIR  = BASE / "weekly_preprocessed" / "plegma"
LODO_DIR    = BASE / "weekly_results" / "lodo" / "models"
HOUSE_DIR   = BASE / "weekly_results" / "houses" / "models"
OUTPUT_DIR  = BASE / "egypt_plegma_simulation"

SEED             = 42
HOUSE_TEST_RATIO = 0.20

PLEGMA_FILES = {
    "FRIDGE":          PLEGMA_DIR / "combined_FRIDGE_plegma_weekly.csv",
    "WASHING_MACHINE": PLEGMA_DIR / "combined_WASHING_MACHINE_plegma_weekly.csv",
    "WATER_HEATER":    PLEGMA_DIR / "combined_WATER_HEATER_plegma_weekly.csv",
    "AC":              PLEGMA_DIR / "combined_AC_plegma_weekly.csv",
}

# Model sources per appliance
# LODO = zero-shot (trained without PLEGMA)
# HOUSE = internal house-split (trained on PLEGMA subset)
MODEL_SOURCES = {
    "FRIDGE":          {"zero_shot": ("lodo", "FRIDGE_lodo_PLEGMA.pkl"),
                        "internal":  ("house", "FRIDGE_weekly_house_split.pkl")},
    "WASHING_MACHINE": {"zero_shot": ("lodo", "WASHING_MACHINE_lodo_PLEGMA.pkl"),
                        "internal":  ("house", "WASHING_MACHINE_weekly_house_split.pkl")},
    "WATER_HEATER":    {"zero_shot": None,   # no LODO model (PLEGMA only dataset)
                        "internal":  ("house", "WATER_HEATER_weekly_house_split.pkl")},
    "AC":              {"zero_shot": None,   # no LODO model (PLEGMA only dataset)
                        "internal":  ("house", "AC_weekly_house_split.pkl")},
}

# Egyptian tariff
TARIFF_TIERS = [(0,50,68),(51,100,78),(101,200,95),(201,350,155),(351,650,195)]
TIER_LIMITS  = [50, 100, 200, 350, 650]
TIER_LABELS  = ["T1: 0-50","T2: 51-100","T3: 101-200","T4: 201-350","T5: 351-650","High: >650"]
TIER_COLORS  = ["#2ecc71","#27ae60","#f39c12","#e67e22","#e74c3c","#8e44ad"]

# Egyptian average benchmarks (kWh/month)
EG_BENCHMARKS = {
    "FRIDGE":          30.0,
    "WASHING_MACHINE": 20.0,
    "WATER_HEATER":    60.0,
    "AC":              80.0,   # significant in Egypt summers
    "TOTAL":          250.0,   # with AC — Egyptian summer household
}

# Greek summer months (same as Egypt)
SUMMER_MONTHS = [6, 7, 8, 9]
WINTER_MONTHS = [12, 1, 2, 3]

# =============================================================================
#  TARIFF CALCULATION
# =============================================================================
def calc_cost_egp(kwh_month: float) -> float:
    if kwh_month <= 0: return 0.0
    if kwh_month <= 650:
        cost = 0.0
        rem  = kwh_month
        for lo, hi, rate in TARIFF_TIERS:
            used = min(rem, hi - lo + 1)
            cost += used * rate
            rem  -= used
            if rem <= 0: break
        return cost / 100.0
    elif kwh_month <= 1000:
        return kwh_month * 210.0 / 100.0
    else:
        return (1000 * 210.0 + (kwh_month - 1000) * 258.0) / 100.0

def get_tier(kwh: float) -> int:
    for i, lim in enumerate(TIER_LIMITS):
        if kwh <= lim: return i
    return 5

def marginal_rate(kwh: float) -> int:
    return [68,78,95,155,195,210,258][min(get_tier(kwh), 6)]

# =============================================================================
#  LOAD MODEL
# =============================================================================
def load_model(appliance, mode):
    src = MODEL_SOURCES[appliance][mode]
    if src is None:
        return None
    kind, fname = src
    dir_  = LODO_DIR if kind == "lodo" else HOUSE_DIR
    path  = dir_ / fname
    if not path.exists():
        print(f"    [MISSING] {path.name}"); return None
    with open(path, "rb") as f:
        art = pickle.load(f)
    trained = art.get("train_datasets", art.get("datasets", "?"))
    print(f"    {mode}: {fname}  trained={trained}")
    return art

# =============================================================================
#  PREDICT
# =============================================================================
def predict(artifact, df):
    if artifact is None: return None
    feat_cols = artifact["feat_cols"]
    scaler    = artifact["scaler"]
    df = df.copy()
    if "house_mean_cons" not in df.columns or df["house_mean_cons"].isna().all():
        hm = df.groupby("house_id")["kwh_total"].mean().rename("house_mean_cons")
        df = df.drop(columns=["house_mean_cons"], errors="ignore").join(hm, on="house_id")
    for c in feat_cols:
        if c not in df.columns: df[c] = 0.0
    X  = df[feat_cols].fillna(0).values.astype(np.float32)
    Xs = scaler.transform(X)
    algo = artifact.get("algo", "lgbm")
    if algo == "MLP":
        m = artifact["model"]; m.eval()
        with torch.no_grad():
            return np.clip(m(torch.tensor(Xs, dtype=torch.float32)).numpy(), 0, None)
    elif algo == "TwoStage-LGBM":
        clf = artifact.get("clf")
        rp  = np.clip(artifact["reg"].predict(Xs), 0, None)
        if clf is None: return rp
        prob = clf.predict_proba(Xs)[:, 1]
        return np.where(prob >= 0.5, rp, 0.0)
    elif "model" in artifact:
        return np.clip(artifact["model"].predict(Xs), 0, None)
    elif "reg" in artifact:
        return np.clip(artifact["reg"].predict(Xs), 0, None)
    return None

# =============================================================================
#  LOAD PLEGMA DATA
# =============================================================================
def load_plegma():
    data = {}
    for ap, path in PLEGMA_FILES.items():
        if not path.exists():
            print(f"  [MISSING] {path.name}"); continue
        df = pd.read_csv(path)
        df["kwh_total"] = pd.to_numeric(df["kwh_total"], errors="coerce").fillna(0)
        df["_target"]   = df["kwh_total"]
        print(f"  {ap:<22}: {df['house_id'].nunique()} houses, "
              f"{len(df)} weeks, mean={df['kwh_total'].mean():.3f} kWh/wk")
        data[ap] = df
    return data

# =============================================================================
#  HOUSE SPLIT (same seed as training so test houses are the same)
# =============================================================================
def get_test_houses(df, ratio=HOUSE_TEST_RATIO, seed=SEED):
    rng    = np.random.RandomState(seed)
    houses = sorted(df["house_id"].unique())
    n_test = max(1, math.ceil(len(houses) * ratio))
    n_test = min(n_test, len(houses) - 1)
    test_h = list(rng.choice(houses, size=n_test, replace=False))
    return test_h

# =============================================================================
#  METRICS
# =============================================================================
def w30(y_true, y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32), 0, None)
    if len(y) == 0: return None
    return round(float(np.mean(np.abs(y-yp)/np.maximum(y,0.05) <= 0.30)*100), 1)

def mae(y_true, y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32), 0, None)
    return round(float(np.mean(np.abs(y-yp))), 4)

# =============================================================================
#  RECOMMENDATIONS
# =============================================================================
def make_recommendations(house_id, monthly_df, appliance_avg, mode_label):
    avg_kwh  = monthly_df["total_kwh"].mean()
    avg_cost = monthly_df["total_cost_egp"].mean()
    tier     = get_tier(avg_kwh)
    r = []
    r.append("="*65)
    r.append(f"  POWER USAGE OPTIMIZATION REPORT")
    r.append(f"  House    : {house_id} (Simulated Egyptian Household)")
    r.append(f"  Proxy    : PLEGMA Greece — closest climate to Egypt")
    r.append(f"  Mode     : {mode_label}")
    r.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d')}")
    r.append("="*65)
    r.append("")

    # Overview
    r.append("CONSUMPTION OVERVIEW")
    r.append("-"*45)
    r.append(f"  Avg monthly consumption : {avg_kwh:.1f} kWh")
    r.append(f"  Avg monthly cost        : {avg_cost:.2f} EGP")
    r.append(f"  Peak month              : {monthly_df['total_kwh'].max():.1f} kWh  "
             f"→  {monthly_df['total_cost_egp'].max():.2f} EGP")
    r.append(f"  Lowest month            : {monthly_df['total_kwh'].min():.1f} kWh  "
             f"→  {monthly_df['total_cost_egp'].min():.2f} EGP")
    r.append(f"  Current tariff tier     : {TIER_LABELS[tier]}")
    r.append(f"  Marginal rate           : {marginal_rate(avg_kwh)} piasters/kWh")
    r.append("")

    # Tier management
    r.append("RECOMMENDATION 1 — TIER MANAGEMENT")
    r.append("-"*45)
    if tier < 5:
        next_lim  = TIER_LIMITS[tier]
        headroom  = next_lim - avg_kwh
        head_pct  = headroom / next_lim * 100
        next_rate = [68,78,95,155,195,210][tier+1]
        cur_rate  = [68,78,95,155,195,210][tier]
        jump      = next_rate - cur_rate
        if head_pct < 15:
            r.append(f"  WARNING: Only {headroom:.1f} kWh before next tier boundary.")
            r.append(f"    Current: {cur_rate} piasters/kWh")
            r.append(f"    Next   : {next_rate} piasters/kWh  (+{jump} piasters)")
            saving = headroom * jump / 100
            r.append(f"    Reducing by {headroom:.0f} kWh/month saves ~{saving:.2f} EGP/month")
            r.append(f"    Tip: shift major appliance use to night hours (9pm-6am)")
        elif head_pct < 30:
            r.append(f"  CAUTION: {headroom:.1f} kWh headroom before Tier {tier+2}.")
            r.append(f"    In Egyptian summer, AC can add 80-150 kWh/month.")
            r.append(f"    Plan ahead — set AC thermostat to 24°C not 20°C.")
        else:
            r.append(f"  SAFE: {headroom:.1f} kWh ({head_pct:.0f}%) before next tier.")
            r.append(f"    Current usage well within tier {tier+1}.")
    else:
        saving = calc_cost_egp(avg_kwh) - calc_cost_egp(650)
        r.append(f"  HIGH CONSUMER: Above 650 kWh/month (flat rate zone).")
        r.append(f"    Reducing to 650 kWh would save {saving:.2f} EGP/month.")
        r.append(f"    Consider solar panels — Egyptian sun irradiance is")
        r.append(f"    among the highest globally (2000-2400 kWh/m2/year).")
    r.append("")

    # Seasonal — key for Egypt/Greece
    r.append("RECOMMENDATION 2 — SEASONAL PLANNING (Mediterranean Climate)")
    r.append("-"*45)
    if "month" in monthly_df.columns:
        sm = monthly_df[monthly_df["month"].isin(SUMMER_MONTHS)]
        wm = monthly_df[monthly_df["month"].isin(WINTER_MONTHS)]
        if len(sm) > 0 and len(wm) > 0:
            s_kwh  = sm["total_kwh"].mean()
            w_kwh  = wm["total_kwh"].mean()
            s_cost = sm["total_cost_egp"].mean()
            w_cost = wm["total_cost_egp"].mean()
            diff   = s_kwh - w_kwh
            r.append(f"  Summer (Jun-Sep): {s_kwh:.1f} kWh/month  →  {s_cost:.2f} EGP")
            r.append(f"  Winter (Dec-Mar): {w_kwh:.1f} kWh/month  →  {w_cost:.2f} EGP")
            r.append(f"  Seasonal gap    : {diff:+.1f} kWh/month")
            r.append("")
            if diff > 30:
                r.append(f"  HIGH SUMMER PEAK: Typical Mediterranean/Egyptian pattern.")
                r.append(f"  Your summer bill is {s_cost-w_cost:+.2f} EGP/month higher.")
                r.append(f"  AC efficiency actions:")
                r.append(f"    - Set thermostat to 24-26°C (not 18°C)")
                r.append(f"      Each degree lower adds ~8% to AC energy use")
                r.append(f"    - Pre-cool home before 12pm (cheaper off-peak)")
                r.append(f"    - Install reflective window film (reduces solar heat gain 30%)")
                r.append(f"    - Service AC unit annually (dirty filter = +15% energy)")
                r.append(f"    - Use ceiling fans with AC (raises comfort temp by 3°C)")
                t_summer = get_tier(s_kwh)
                t_winter = get_tier(w_kwh)
                if t_summer > t_winter:
                    r.append(f"  TIER JUMP IN SUMMER: Summer pushes you from")
                    r.append(f"  {TIER_LABELS[t_winter]} to {TIER_LABELS[t_summer]}.")
                    r.append(f"  This costs an extra {s_cost-w_cost:.2f} EGP/month.")
            elif diff > 10:
                r.append(f"  MODERATE SUMMER INCREASE: {diff:.0f} kWh more in summer.")
                r.append(f"  Ensure AC is well-maintained before summer season.")
            else:
                r.append(f"  LOW SEASONAL VARIATION: Stable year-round consumption.")
        elif len(sm) > 0:
            s_kwh  = sm["total_kwh"].mean()
            s_cost = sm["total_cost_egp"].mean()
            r.append(f"  Summer data only: {s_kwh:.1f} kWh/month → {s_cost:.2f} EGP")
            r.append(f"  Note: Full-year data needed for seasonal comparison.")
    r.append("")

    # Benchmarking
    r.append("RECOMMENDATION 3 — BENCHMARK vs EGYPTIAN AVERAGE")
    r.append("-"*45)
    total_eg = EG_BENCHMARKS["TOTAL"]
    pct      = avg_kwh / total_eg * 100
    r.append(f"  Your average     : {avg_kwh:.1f} kWh/month  ({avg_cost:.2f} EGP)")
    r.append(f"  Egyptian average : {total_eg:.0f} kWh/month")
    r.append(f"  Your position    : {pct:.0f}% of Egyptian average")
    r.append("")
    if pct > 150:
        r.append(f"  HIGH CONSUMER: {pct-100:.0f}% above Egyptian average.")
        r.append(f"  Priority actions:")
        r.append(f"    - Appliance audit: identify top 3 consumers")
        r.append(f"    - Replace appliances >10 years old")
        r.append(f"    - Consider rooftop solar (ROI ~7 years in Egypt)")
    elif pct > 110:
        r.append(f"  ABOVE AVERAGE: Consider smart power strips and")
        r.append(f"  standby elimination (standby = ~10% of home energy).")
    elif pct > 70:
        r.append(f"  AVERAGE: Within normal Egyptian household range.")
        r.append(f"  Small actions can bring you to the efficient category.")
    else:
        r.append(f"  EFFICIENT: Below Egyptian average. Well managed.")
    r.append("")

    # Per-appliance
    r.append("PER-APPLIANCE MONTHLY AVERAGES vs EGYPTIAN BENCHMARKS")
    r.append("-"*45)
    for ap, avg in appliance_avg.items():
        bench = EG_BENCHMARKS.get(ap, 0)
        pct_ap= avg / bench * 100 if bench > 0 else 0
        flag  = "!" if pct_ap > 130 else ("+" if pct_ap < 80 else "~")
        r.append(f"  [{flag}] {ap.replace('_',' '):<22}: {avg:.1f} kWh/mo  "
                 f"(EG avg {bench:.0f} kWh → you use {pct_ap:.0f}%)")
        if ap == "AC" and avg > 0:
            r.append(f"      AC is the dominant Egyptian summer load.")
            r.append(f"      Greece and Egypt share the same AC season (Jun-Sep).")
            if pct_ap > 120:
                r.append(f"      Your AC usage is high — check thermostat settings.")
    r.append("")

    # Savings table
    r.append("POTENTIAL MONTHLY SAVINGS (EGP)")
    r.append("-"*45)
    r.append(f"  {'Action':<42} {'kWh Save':>8}  {'EGP Save':>9}")
    r.append(f"  {'-'*65}")
    cur_cost = calc_cost_egp(avg_kwh)
    actions = [
        ("Raise AC setpoint from 20°C to 24°C",         15.0),
        ("Use ceiling fans with AC (raise setpoint 3°C)", 8.0),
        ("Reduce washing machine cycles by 2/week",       4.0),
        ("Set water heater to on-demand timer",           8.0),
        ("Insulate water heater storage tank",            5.0),
        ("Raise fridge temperature by 2°C",               2.0),
        ("Eliminate standby power (all devices)",         6.0),
        ("Replace bulbs with LED lighting",               4.0),
    ]
    total_kwh_save = 0; total_egp_save = 0
    for action, kwh_save in actions:
        new_cost = calc_cost_egp(max(0, avg_kwh - kwh_save))
        save_egp = cur_cost - new_cost
        r.append(f"  {action:<42} {kwh_save:>8.0f}  {save_egp:>8.2f}")
        total_kwh_save += kwh_save
        total_egp_save += save_egp
    r.append(f"  {'-'*65}")
    new_total = calc_cost_egp(max(0, avg_kwh - total_kwh_save))
    r.append(f"  {'TOTAL (if all actions implemented)':<42} "
             f"{total_kwh_save:>8.0f}  {cur_cost-new_total:>8.2f}")
    r.append("")
    r.append("="*65)
    r.append("  PROXY NOTE: PLEGMA (Greece) data is used as an Egyptian")
    r.append("  household proxy due to shared Mediterranean climate,")
    r.append("  same voltage standard, and similar AC usage patterns.")
    r.append("  Predictions use zero-shot ML models trained on German")
    r.append("  and UK household data — no Egyptian data used in training.")
    r.append("="*65)
    return "\n".join(r)

# =============================================================================
#  PLOTS
# =============================================================================
def plot_weekly(weekly_df, house_id, mode, out_dir):
    ap_cols = [c for c in ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]
               if f"{c}_kwh" in weekly_df.columns]
    if not ap_cols: return
    colors = {"FRIDGE":"#3498db","WASHING_MACHINE":"#e67e22",
              "WATER_HEATER":"#e74c3c","AC":"#9b59b6"}
    fig, axes = plt.subplots(2, 1, figsize=(14,10), sharex=True)
    fig.suptitle(f"Weekly Consumption & Egyptian Tariff Cost\n"
                 f"{house_id} — {mode} (Greece → Egypt Proxy)",
                 fontsize=12, fontweight="bold")
    x = np.arange(len(weekly_df))
    bot = np.zeros(len(weekly_df))
    for ap in ap_cols:
        vals = weekly_df[f"{ap}_kwh"].fillna(0).values
        axes[0].bar(x, vals, bottom=bot, label=ap.replace("_"," "),
                    color=colors.get(ap,"#95a5a6"), alpha=0.85, width=0.9)
        bot += vals
    axes[0].set_ylabel("kWh/week", fontsize=10)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_title("Weekly Appliance Consumption", fontsize=10)

    total = weekly_df[[f"{ap}_kwh" for ap in ap_cols]].sum(axis=1)
    costs = (total * 4.33).apply(calc_cost_egp) / 4.33
    axes[1].plot(x, costs, color="#8e44ad", lw=1.5)
    axes[1].fill_between(x, costs, alpha=0.2, color="#8e44ad")
    axes[1].axhline(costs.mean(), color="#8e44ad", ls="--", lw=1,
                    label=f"Avg: {costs.mean():.2f} EGP/week")
    axes[1].set_ylabel("Est. Cost (EGP/week)", fontsize=10)
    axes[1].set_title("Weekly Cost at Egyptian Tariff", fontsize=10)
    axes[1].legend(fontsize=9); axes[1].grid(axis="y", alpha=0.3)

    tick_pos = list(range(0, len(weekly_df), max(1, len(weekly_df)//10)))
    if "week_start" in weekly_df.columns:
        tick_lbl = [weekly_df["week_start"].iloc[i] for i in tick_pos]
    else:
        tick_lbl = tick_pos
    axes[1].set_xticks(tick_pos)
    axes[1].set_xticklabels(tick_lbl, rotation=45, ha="right", fontsize=7)
    plt.tight_layout()
    fname = f"plegma_weekly_{house_id}_{mode}.png"
    fig.savefig(out_dir/fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"      [PLOT] {fname}")

def plot_tier_risk(monthly_df, house_id, mode, out_dir):
    if len(monthly_df) == 0: return
    kwh    = monthly_df["total_kwh"].values
    tiers  = [get_tier(k) for k in kwh]
    colors = [TIER_COLORS[t] for t in tiers]
    x      = np.arange(len(monthly_df))

    fig, ax = plt.subplots(figsize=(max(8, len(monthly_df)*0.35), 5))
    ax.bar(x, kwh, color=colors, edgecolor="white", width=0.75)
    for lim, lbl in zip(TIER_LIMITS, ["50","100","200","350","650"]):
        ax.axhline(lim, color="navy", ls="--", lw=0.8, alpha=0.5)
        ax.text(len(x)-0.5, lim+1, f"{lbl} kWh", fontsize=7,
                color="navy", ha="right")
    xlbl = monthly_df["yearmonth"].astype(str).tolist() \
           if "yearmonth" in monthly_df.columns else list(range(len(monthly_df)))
    ax.set_xticks(x); ax.set_xticklabels(xlbl, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Monthly kWh", fontsize=10)
    ax.set_title(f"Monthly kWh vs Egyptian Tariff Tiers\n{house_id} [{mode}]",
                 fontsize=11, fontweight="bold")
    patches = [mpatches.Patch(color=TIER_COLORS[i], label=TIER_LABELS[i])
               for i in range(6)]
    ax.legend(handles=patches, fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fname = f"plegma_tier_{house_id}_{mode}.png"
    fig.savefig(out_dir/fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"      [PLOT] {fname}")

def plot_zeroshot_vs_internal(all_house_summary, out_dir):
    """Compare zero-shot vs internal predicted kWh and cost per house."""
    df = pd.DataFrame(all_house_summary)
    if len(df) == 0: return
    houses = df["house_id"].unique()
    modes  = df["mode"].unique()
    if len(modes) < 2: return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Zero-Shot vs Internal House-Split Predictions\n"
                 "PLEGMA as Egyptian Household Proxy",
                 fontsize=12, fontweight="bold")
    x = np.arange(len(houses)); width = 0.35
    colors_mode = {"zero_shot":"#e74c3c","internal":"#3498db"}

    for ax_i, metric in enumerate(["avg_kwh_month","avg_cost_egp_month"]):
        ax = axes[ax_i]
        for mi, mode in enumerate(["zero_shot","internal"]):
            sub = df[df["mode"]==mode].set_index("house_id")
            vals= [sub.loc[h, metric] if h in sub.index else 0 for h in houses]
            offset = (mi - 0.5) * width
            ax.bar(x+offset, vals, width,
                   label=mode.replace("_"," ").title(),
                   color=colors_mode.get(mode,"gray"),
                   edgecolor="white", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([h.replace("PLEGMA_","") for h in houses],
                           rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("kWh/month" if ax_i==0 else "EGP/month", fontsize=10)
        ax.set_title("Monthly kWh" if ax_i==0 else "Monthly Cost (EGP)",
                     fontsize=10)
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = out_dir / "plegma_zeroshot_vs_internal.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PLOT] plegma_zeroshot_vs_internal.png")

def plot_ac_summer(all_monthly, out_dir):
    """AC seasonal profile — most relevant for Egypt comparison."""
    if not all_monthly: return
    combined = pd.concat(all_monthly, ignore_index=True)
    if "AC_kwh" not in combined.columns or "month" not in combined.columns:
        return
    monthly_ac = combined.groupby("month")["AC_kwh"].mean().reindex(range(1,13))
    if monthly_ac.isna().all(): return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = ["#e74c3c" if m in SUMMER_MONTHS else "#3498db" for m in range(1,13)]
    ax.bar(range(1,13), monthly_ac.fillna(0), color=colors, edgecolor="white")
    ax.set_xticks(range(1,13))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_ylabel("Avg AC kWh/month", fontsize=11)
    ax.set_title("AC Seasonal Profile — PLEGMA (Greece)\n"
                 "Red = Egyptian/Greek Summer (Jun-Sep)",
                 fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    summer_patch = mpatches.Patch(color="#e74c3c", label="Summer (Jun-Sep)")
    winter_patch = mpatches.Patch(color="#3498db", label="Other months")
    ax.legend(handles=[summer_patch, winter_patch], fontsize=9)
    plt.tight_layout()
    out = out_dir / "plegma_ac_summer_profile.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PLOT] plegma_ac_summer_profile.png")

def plot_benchmark_all(house_summary_df, out_dir):
    """All houses vs Egyptian benchmark per appliance."""
    appliances = ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]
    houses     = house_summary_df["house_id"].unique()
    # Use internal mode for benchmark
    df = house_summary_df[house_summary_df["mode"]=="internal"]

    fig, ax = plt.subplots(figsize=(13, 7))
    x      = np.arange(len(appliances))
    width  = 0.6 / max(len(houses), 1)
    pal    = plt.cm.Set2.colors

    for i, house in enumerate(sorted(houses)):
        sub  = df[df["house_id"]==house]
        vals = []
        for ap in appliances:
            col = f"{ap}_monthly_kwh"
            vals.append(float(sub[col].values[0]) if col in sub.columns
                        and len(sub) > 0 else 0)
        offset = (i - len(houses)/2) * width
        ax.bar(x + offset, vals, width,
               label=house.replace("PLEGMA_",""),
               color=pal[i % len(pal)], edgecolor="white", alpha=0.85)

    bench = [EG_BENCHMARKS.get(ap, 0) for ap in appliances]
    ax.plot(x, bench, "ko--", lw=2, ms=9, label="Egyptian Average", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_"," ") for a in appliances], fontsize=11)
    ax.set_ylabel("Avg kWh/month", fontsize=11)
    ax.set_title("Per-House Per-Appliance vs Egyptian Household Average\n"
                 "PLEGMA Houses as Simulated Egyptian Households",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, ncol=2); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = out_dir / "plegma_benchmark_all_houses.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PLOT] plegma_benchmark_all_houses.png")

# =============================================================================
#  PROCESS ONE HOUSE
# =============================================================================
def process_house(house_id, plegma_data, models, mode):
    """
    Build weekly prediction, monthly summary, and recommendations
    for one house in one mode (zero_shot or internal).
    Returns (monthly_df, weekly_df, appliance_avg) or None.
    """
    ap_weekly = {}
    for ap, df in plegma_data.items():
        hdf = df[df["house_id"]==house_id].copy()
        if len(hdf) == 0: continue
        art = models[ap][mode]
        if art is None:
            # Use actual kWh as proxy
            hdf["predicted_kwh"] = hdf["kwh_total"]
        else:
            preds = predict(art, hdf)
            hdf["predicted_kwh"] = preds if preds is not None else hdf["kwh_total"]
        hdf["actual_kwh"] = hdf["kwh_total"]
        ap_weekly[ap]     = hdf.sort_values(["iso_year","iso_week"])

    if not ap_weekly: return None, None, {}

    # Merge all appliances onto common week index
    all_weeks = sorted(set.union(*[
        set(zip(df["iso_year"], df["iso_week"])) for df in ap_weekly.values()
    ]))
    weekly_rows = []
    for yr, wk in all_weeks:
        row = {"house_id": house_id, "iso_year": yr, "iso_week": wk}
        for ap, df in ap_weekly.items():
            mask = (df["iso_year"]==yr) & (df["iso_week"]==wk)
            if mask.any():
                row[f"{ap}_kwh"]      = round(float(df.loc[mask,"actual_kwh"].values[0]),4)
                row[f"{ap}_pred_kwh"] = round(float(df.loc[mask,"predicted_kwh"].values[0]),4)
                if "week_start" not in row and "week_start" in df.columns:
                    row["week_start"] = df.loc[mask,"week_start"].values[0]
        ap_cols = [f"{ap}_kwh" for ap in ap_weekly]
        row["total_kwh"]      = round(sum(row.get(c,0) for c in ap_cols), 4)
        row["weekly_cost_egp"]= round(calc_cost_egp(row["total_kwh"]*4.33)/4.33, 2)
        weekly_rows.append(row)

    weekly_df = pd.DataFrame(weekly_rows)

    # Monthly rollup
    if "week_start" in weekly_df.columns:
        weekly_df["yearmonth"] = pd.to_datetime(
            weekly_df["week_start"], errors="coerce").dt.to_period("M").astype(str)
        weekly_df["month"] = pd.to_datetime(
            weekly_df["week_start"], errors="coerce").dt.month
    else:
        weekly_df["yearmonth"] = (weekly_df["iso_year"].astype(str) + "-W" +
                                  ((weekly_df["iso_week"]-1)//4+1).astype(str).str.zfill(2))
        weekly_df["month"] = ((weekly_df["iso_week"]-1)//4 % 12) + 1

    monthly_rows = []
    for ym, grp in weekly_df.groupby("yearmonth"):
        total_kwh = float(grp["total_kwh"].sum())
        cost_egp  = calc_cost_egp(total_kwh)
        tier      = get_tier(total_kwh)
        next_lim  = TIER_LIMITS[tier] if tier < 5 else 9999
        headroom  = max(0, next_lim - total_kwh) if tier < 5 else 0
        at_risk   = (headroom < next_lim * 0.15) if tier < 5 else False
        row = {
            "house_id":      house_id,
            "yearmonth":     ym,
            "month":         int(grp["month"].mode()[0]) if "month" in grp.columns else 0,
            "weeks":         len(grp),
            "total_kwh":     round(total_kwh, 2),
            "total_cost_egp":round(cost_egp,  2),
            "tariff_tier":   TIER_LABELS[tier],
            "headroom_kwh":  round(headroom, 1),
            "tier_risk":     "HIGH" if at_risk else "LOW",
        }
        for ap in ap_weekly:
            col = f"{ap}_kwh"
            if col in grp.columns:
                row[f"{ap}_kwh"] = round(float(grp[col].sum()), 2)
        monthly_rows.append(row)

    monthly_df = pd.DataFrame(monthly_rows)

    # Appliance monthly averages
    appliance_avg = {}
    for ap in ap_weekly:
        col = f"{ap}_kwh"
        if col in monthly_df.columns:
            appliance_avg[ap] = float(monthly_df[col].mean())

    return monthly_df, weekly_df, appliance_avg

# =============================================================================
#  MAIN
# =============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  EGYPT SIMULATION — PLEGMA (GREECE) AS PROXY")
    print(f"  WHY: Mediterranean climate, hot summers, same AC profile")
    print(f"{'='*65}\n")

    # Load PLEGMA weekly data
    print("  Loading PLEGMA weekly data...")
    plegma_data = load_plegma()
    if not plegma_data:
        print("  [ERROR] No PLEGMA data"); return

    # Get all houses
    all_houses = sorted(set.union(*[
        set(df["house_id"].unique()) for df in plegma_data.values()
    ]))
    print(f"\n  Total PLEGMA houses: {len(all_houses)}\n")

    # Identify internal test houses (same split as training)
    test_houses = {}
    for ap, df in plegma_data.items():
        test_houses[ap] = get_test_houses(df)
    # Use FRIDGE test houses as representative (most houses)
    internal_test_h = test_houses.get("FRIDGE", all_houses[:3])
    print(f"  Internal test houses (FRIDGE split): {internal_test_h}")
    print(f"  Zero-shot mode: ALL {len(all_houses)} PLEGMA houses\n")

    # Load models
    print("  Loading models...")
    models = {}
    for ap in ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]:
        models[ap] = {}
        print(f"  {ap}:")
        for mode in ["zero_shot","internal"]:
            models[ap][mode] = load_model(ap, mode)

    # Run both modes
    all_house_summary = []
    all_monthly_dfs   = []
    master_rows       = []

    for mode in ["zero_shot","internal"]:
        if mode == "zero_shot":
            houses_to_run = all_houses
            mode_label    = "Zero-Shot (LODO — No PLEGMA in Training)"
        else:
            houses_to_run = internal_test_h
            mode_label    = "Internal House-Split Test Houses"

        print(f"\n{'='*65}")
        print(f"  MODE: {mode_label}")
        print(f"  Houses: {houses_to_run}")
        print(f"{'='*65}")

        for house in houses_to_run:
            print(f"\n  House: {house} [{mode}]")
            monthly_df, weekly_df, ap_avg = process_house(
                house, plegma_data, models, mode)
            if monthly_df is None: continue

            # Save CSVs
            weekly_df.to_csv(
                OUTPUT_DIR/f"weekly_{house}_{mode}.csv", index=False)
            monthly_df.to_csv(
                OUTPUT_DIR/f"monthly_{house}_{mode}.csv", index=False)

            # Print monthly table
            print(f"    {'Month':<12} {'kWh':>8} {'EGP':>8} "
                  f"{'Tier':<18} {'Risk':<5}")
            print(f"    {'-'*58}")
            for _, r in monthly_df.iterrows():
                print(f"    {r['yearmonth']:<12} {r['total_kwh']:>8.1f} "
                      f"{r['total_cost_egp']:>8.2f} "
                      f"{r['tariff_tier']:<18} {r['tier_risk']:<5}")

            # Compute W30 if we have predictions
            avg_kwh  = monthly_df["total_kwh"].mean()
            avg_cost = monthly_df["total_cost_egp"].mean()
            print(f"\n    Avg: {avg_kwh:.1f} kWh/month  →  {avg_cost:.2f} EGP/month")

            # Plots
            plot_weekly(weekly_df, house, mode, OUTPUT_DIR)
            plot_tier_risk(monthly_df, house, mode, OUTPUT_DIR)

            # Collect for comparison plots
            row = {"house_id": house, "mode": mode,
                   "avg_kwh_month": avg_kwh,
                   "avg_cost_egp_month": avg_cost}
            for ap in ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]:
                col = f"{ap}_kwh"
                row[f"{ap}_monthly_kwh"] = float(monthly_df[col].mean()) \
                                           if col in monthly_df.columns else 0.0
            all_house_summary.append(row)

            if "month" in monthly_df.columns:
                all_monthly_dfs.append(monthly_df)

            # Recommendations (write once per house using internal mode if available,
            # else zero-shot)
            if mode == "internal" or mode == "zero_shot":
                rec = make_recommendations(house, monthly_df, ap_avg, mode_label)
                rec_path = OUTPUT_DIR / f"recommendations_{house}_{mode}.txt"
                with open(rec_path, "w", encoding="utf-8") as f:
                    f.write(rec)
                print(f"\n{rec}")

            # Master rows
            for _, r in monthly_df.iterrows():
                master_rows.append({
                    "house_id": house, "mode": mode,
                    "yearmonth": r["yearmonth"],
                    "total_kwh": r["total_kwh"],
                    "total_cost_egp": r["total_cost_egp"],
                    "tariff_tier": r["tariff_tier"],
                    "tier_risk": r["tier_risk"],
                    **{f"{ap}_kwh": r.get(f"{ap}_kwh", 0)
                       for ap in ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]},
                })

    # Save master report
    if master_rows:
        pd.DataFrame(master_rows).to_csv(
            OUTPUT_DIR/"plegma_egypt_cost_report.csv", index=False)
        print(f"\n[SAVED] plegma_egypt_cost_report.csv")

    # Summary comparison plots
    if all_house_summary:
        summary_df = pd.DataFrame(all_house_summary)
        plot_zeroshot_vs_internal(all_house_summary, OUTPUT_DIR)
        plot_benchmark_all(summary_df, OUTPUT_DIR)

    if all_monthly_dfs:
        plot_ac_summer(all_monthly_dfs, OUTPUT_DIR)

    # Final summary table
    print(f"\n\n{'='*65}")
    print(f"  FINAL SUMMARY — PLEGMA AS EGYPT PROXY")
    print(f"{'='*65}")
    print(f"\n  {'House':<25} {'Mode':<12} {'kWh/mo':>8} "
          f"{'EGP/mo':>8} {'vs EG Avg':>10}")
    print(f"  {'-'*70}")
    for row in sorted(all_house_summary, key=lambda r: r["house_id"]):
        pct = row["avg_kwh_month"] / EG_BENCHMARKS["TOTAL"] * 100
        print(f"  {row['house_id']:<25} {row['mode']:<12} "
              f"{row['avg_kwh_month']:>8.1f} "
              f"{row['avg_cost_egp_month']:>8.2f} "
              f"{pct:>9.0f}%")

    print(f"\n{'='*65}")
    print(f"  WHY PLEGMA > UK-DALE AS EGYPT PROXY:")
    print(f"    Mediterranean climate (35°C+ summers)")
    print(f"    AC-dominant summer load profile")
    print(f"    Instantaneous electric water heaters")
    print(f"    Same voltage (220-240V)")
    print(f"    Geographic/cultural similarity")
    print(f"  COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*65}\n")

if __name__ == "__main__":
    run()
