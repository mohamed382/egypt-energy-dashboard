"""
=============================================================================
  AI-DRIVEN POWER USAGE PREDICTION, COST ESTIMATION & OPTIMIZATION
  Egyptian Household Simulation using UK-DALE as Proxy Data
  -----------------------------------------------------------------------
  Treats UK-DALE weekly appliance consumption as simulated Egyptian household
  data. Uses zero-shot predictions from weekly models trained on
  PLEGMA+DEDDIAG+REFIT (LODO best configuration).

  Egyptian Electricity Tariff (Residential - Al-Istikhlamat Al-Manziliya):
  ─────────────────────────────────────────────────────────────────────────
  For consumers 0-650 kWh/month (tiered bands):
    Band 1:   0-50   kWh  →  68  piasters/kWh
    Band 2:  51-100  kWh  →  78  piasters/kWh
    Band 3: 101-200  kWh  →  95  piasters/kWh
    Band 4: 201-350  kWh  → 155  piasters/kWh
    Band 5: 351-650  kWh  → 195  piasters/kWh

  For consumers > 650 kWh/month (flat rates):
    0-1000   kWh → 210 piasters/kWh
    >1000    kWh → 258 piasters/kWh

  Egyptian Average Household Benchmarks (GCAM / OEAMEA estimates):
    FRIDGE:          ~35-45 kWh/month  (old units) / 20-30 kWh (A-class)
    WASHING MACHINE: ~15-25 kWh/month
    WATER HEATER:    ~40-80 kWh/month  (electric instantaneous)
    TOTAL HOUSEHOLD: ~200-400 kWh/month (typical Egyptian family)

  INPUTS:
    - UK-DALE weekly preprocessed CSVs from weekly_preprocessed/ukdale/
    - Trained weekly models from weekly_results/lodo/
      (FRIDGE: PLEGMA+DEDDIAG+REFIT trained)
      (WM: PLEGMA+DEDDIAG+REFIT trained)

  OUTPUTS -> egypt_simulation/
    weekly_predictions_{BUILDING}.csv   per house weekly detail
    monthly_summary_{BUILDING}.csv      monthly rollup with tiers + cost
    recommendations_{BUILDING}.txt      optimization recommendations
    egypt_cost_report.csv               all buildings combined summary
    egypt_weekly_consumption_plot.png   consumption + cost time series
    egypt_tier_risk_plot.png            tier crossing risk per month
    egypt_benchmark_plot.png            vs Egyptian household average
=============================================================================
"""

import warnings, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import torch, torch.nn as nn

# =============================================================================
#  MLP CLASS (must match training architecture)
# =============================================================================
HIDDEN_DIMS = [128, 64, 32]; DROPOUT = 0.3

class ApplianceMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        prev = input_dim
        for h in HIDDEN_DIMS:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(DROPOUT)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x).squeeze(-1)

# =============================================================================
#  CONFIG
# =============================================================================
BASE        = Path(r"W:\Projects\Grad Project")
WEEKLY_DIR  = BASE / "weekly_preprocessed" / "ukdale"
MODELS_DIR  = BASE / "weekly_results" / "lodo"   # LODO best models
OUTPUT_DIR  = BASE / "egypt_simulation"

# LODO best models: trained on PLEGMA+DEDDIAG+REFIT, tested zero-shot on UKDALE
# These are saved during weekly_lodo_eval.py — we need to re-save them
# Fallback: use weekly_results/houses models if LODO pkl not found
LODO_MODELS_DIR  = BASE / "weekly_results" / "lodo" / "models"
HOUSE_MODELS_DIR = BASE / "weekly_results" / "houses" / "models"

UKDALE_FILES = {
    "FRIDGE":          WEEKLY_DIR / "combined_FRIDGE_ukdale_weekly.csv",
    "WASHING_MACHINE": WEEKLY_DIR / "combined_WASHING_MACHINE_ukdale_weekly.csv",
    "WATER_HEATER":    WEEKLY_DIR / "combined_WATER_HEATER_ukdale_weekly.csv",
}

# =============================================================================
#  EGYPTIAN TARIFF
# =============================================================================
TARIFF_LOW_TIERS = [
    (0,    50,   68.0),   # piasters per kWh
    (51,  100,   78.0),
    (101, 200,   95.0),
    (201, 350,  155.0),
    (351, 650,  195.0),
]
TIER_LABELS = ["Tier 1\n0-50 kWh", "Tier 2\n51-100 kWh",
               "Tier 3\n101-200 kWh", "Tier 4\n201-350 kWh",
               "Tier 5\n351-650 kWh", "High\n>650 kWh"]
TIER_LIMITS  = [50, 100, 200, 350, 650]
TIER_COLORS  = ["#2ecc71","#27ae60","#f39c12","#e67e22","#e74c3c","#8e44ad"]

# Egyptian average household benchmarks (kWh/month)
EG_BENCHMARKS = {
    "FRIDGE":          30.0,   # efficient A-class unit
    "WASHING_MACHINE": 20.0,
    "WATER_HEATER":    60.0,
    "TOTAL":          200.0,   # typical middle-income Egyptian family
}

def calc_monthly_cost_egp(kwh_month: float) -> float:
    """
    Compute Egyptian electricity bill for given monthly kWh.
    Returns cost in EGP (Egyptian Pounds).
    """
    if kwh_month <= 0:
        return 0.0
    if kwh_month <= 650:
        cost_piasters = 0.0
        remaining = kwh_month
        for lo, hi, rate in TARIFF_LOW_TIERS:
            band = hi - lo + 1
            used = min(remaining, band)
            cost_piasters += used * rate
            remaining -= used
            if remaining <= 0:
                break
        return cost_piasters / 100.0
    elif kwh_month <= 1000:
        return kwh_month * 210.0 / 100.0
    else:
        return (1000 * 210.0 + (kwh_month - 1000) * 258.0) / 100.0

def weekly_to_monthly_cost(kwh_week: float) -> float:
    """Approximate monthly cost from weekly kWh (x4.33 weeks/month)."""
    return calc_monthly_cost_egp(kwh_week * 4.33)

def get_tier(kwh_month: float) -> int:
    """Return tier index 0-5 for monthly consumption."""
    for i, lim in enumerate(TIER_LIMITS):
        if kwh_month <= lim:
            return i
    return 5

def piasters_per_kwh(kwh_month: float) -> float:
    """Marginal rate at this consumption level."""
    t = get_tier(kwh_month)
    rates = [68, 78, 95, 155, 195, 210]
    return rates[t]

# =============================================================================
#  MODEL LOADING
# =============================================================================
def load_model(appliance):
    """Try LODO model first, fall back to house-split model."""
    lodo_path  = LODO_MODELS_DIR  / f"{appliance}_lodo_UKDALE.pkl"
    house_path = HOUSE_MODELS_DIR / f"{appliance}_weekly_house_split.pkl"
    for path in [lodo_path, house_path]:
        if path.exists():
            with open(path, "rb") as f:
                artifact = pickle.load(f)
            print(f"  Loaded model: {path.name}  "
                  f"(algo={artifact.get('algo','?')}, "
                  f"trained on={artifact.get('datasets','?')})")
            return artifact
    print(f"  [WARN] No model found for {appliance} — using actual kWh only")
    return None

# =============================================================================
#  PREDICT
# =============================================================================
def predict(artifact, df):
    if artifact is None:
        return None
    feat_cols = artifact["feat_cols"]
    scaler    = artifact["scaler"]
    df = df.copy()
    if "house_mean_cons" not in df.columns or df["house_mean_cons"].isna().all():
        hm = df.groupby("house_id")["kwh_total"].mean().rename("house_mean_cons")
        df = df.drop(columns=["house_mean_cons"], errors="ignore").join(hm, on="house_id")
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0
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
#  LOAD UKDALE WEEKLY DATA
# =============================================================================
def load_ukdale():
    all_data = {}
    for appliance, path in UKDALE_FILES.items():
        if not path.exists():
            print(f"  [MISSING] {path.name}"); continue
        df = pd.read_csv(path)
        df["kwh_total"] = pd.to_numeric(df["kwh_total"], errors="coerce").fillna(0)
        df["_target"]   = df["kwh_total"]
        print(f"  {appliance}: {df['house_id'].nunique()} buildings, "
              f"{len(df)} weeks, mean={df['kwh_total'].mean():.3f} kWh/wk")
        all_data[appliance] = df
    return all_data

# =============================================================================
#  GENERATE RECOMMENDATIONS
# =============================================================================
def generate_recommendations(building_id, monthly_summary, appliance_monthly):
    """
    Generate actionable optimization recommendations for a simulated
    Egyptian household based on:
      1. Tier management: proximity to next tier boundary
      2. Seasonal advice: summer AC/WH spikes
      3. Comparative benchmarking: vs Egyptian average
    """
    recs = []
    recs.append(f"{'='*65}")
    recs.append(f"  POWER USAGE OPTIMIZATION REPORT")
    recs.append(f"  Household: {building_id} (Simulated Egyptian Household)")
    recs.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d')}")
    recs.append(f"{'='*65}")
    recs.append("")

    # ── Total consumption summary ──────────────────────────────────────────
    avg_monthly = monthly_summary["total_kwh"].mean()
    avg_cost    = monthly_summary["total_cost_egp"].mean()
    max_monthly = monthly_summary["total_kwh"].max()
    min_monthly = monthly_summary["total_kwh"].min()

    recs.append("CONSUMPTION OVERVIEW")
    recs.append("-" * 40)
    recs.append(f"  Average monthly consumption : {avg_monthly:.1f} kWh")
    recs.append(f"  Average monthly cost        : {avg_cost:.2f} EGP")
    recs.append(f"  Peak month consumption      : {max_monthly:.1f} kWh")
    recs.append(f"  Lowest month consumption    : {min_monthly:.1f} kWh")
    recs.append(f"  Current tier                : {TIER_LABELS[get_tier(avg_monthly)]}")
    recs.append(f"  Marginal rate               : {piasters_per_kwh(avg_monthly):.0f} piasters/kWh")
    recs.append("")

    # ── Recommendation 1: Tier management ─────────────────────────────────
    recs.append("RECOMMENDATION 1 — TIER MANAGEMENT")
    recs.append("-" * 40)
    current_tier  = get_tier(avg_monthly)
    if current_tier < 5:
        next_limit    = TIER_LIMITS[current_tier]
        headroom      = next_limit - avg_monthly
        headroom_pct  = headroom / next_limit * 100
        next_rate     = [68, 78, 95, 155, 195, 210][current_tier + 1]
        current_rate  = [68, 78, 95, 155, 195, 210][current_tier]
        rate_jump     = next_rate - current_rate
        if headroom_pct < 15:
            recs.append(f"  ⚠ WARNING: You are only {headroom:.1f} kWh away from")
            recs.append(f"    crossing into the next pricing tier.")
            recs.append(f"    Current rate:  {current_rate} piasters/kWh")
            recs.append(f"    Next tier rate: {next_rate} piasters/kWh (+{rate_jump})")
            recs.append(f"    Action: Reduce consumption by {headroom:.0f} kWh/month")
            recs.append(f"    to stay within current tier and avoid a rate increase.")
            monthly_savings = headroom * rate_jump / 100
            recs.append(f"    Potential savings: up to {monthly_savings:.2f} EGP/month")
        elif headroom_pct < 30:
            recs.append(f"  ℹ INFO: You have {headroom:.1f} kWh headroom before")
            recs.append(f"    crossing to the next tier ({next_limit} kWh boundary).")
            recs.append(f"    Monitor consumption in summer months when cooling")
            recs.append(f"    loads typically increase consumption significantly.")
        else:
            recs.append(f"  ✓ SAFE: You have {headroom:.1f} kWh ({headroom_pct:.0f}%) headroom")
            recs.append(f"    before the next tier boundary ({next_limit} kWh).")
            recs.append(f"    Your current consumption is well within your tier.")
    else:
        recs.append(f"  ⚠ HIGH CONSUMER: Monthly consumption exceeds 650 kWh.")
        recs.append(f"    You are in the flat-rate zone (210 piasters/kWh or higher).")
        recs.append(f"    Reducing below 650 kWh/month would move you to the tiered")
        recs.append(f"    structure with potential savings of up to")
        over = avg_monthly - 650
        saving = calc_monthly_cost_egp(avg_monthly) - calc_monthly_cost_egp(650)
        recs.append(f"    {saving:.2f} EGP/month.")
    recs.append("")

    # ── Recommendation 2: Seasonal advice ─────────────────────────────────
    recs.append("RECOMMENDATION 2 — SEASONAL PLANNING")
    recs.append("-" * 40)
    if "month" in monthly_summary.columns:
        summer_months = monthly_summary[monthly_summary["month"].isin([6,7,8,9])]
        winter_months = monthly_summary[monthly_summary["month"].isin([12,1,2,3])]
        if len(summer_months) > 0 and len(winter_months) > 0:
            summer_avg = summer_months["total_kwh"].mean()
            winter_avg = winter_months["total_kwh"].mean()
            summer_cost = summer_months["total_cost_egp"].mean()
            winter_cost = winter_months["total_cost_egp"].mean()
            seasonal_diff = summer_avg - winter_avg

            recs.append(f"  Summer average (Jun-Sep): {summer_avg:.1f} kWh  →  {summer_cost:.2f} EGP/month")
            recs.append(f"  Winter average (Dec-Mar): {winter_avg:.1f} kWh  →  {winter_cost:.2f} EGP/month")
            recs.append(f"  Seasonal difference      : {seasonal_diff:+.1f} kWh/month")
            recs.append("")

            if seasonal_diff > 50:
                recs.append(f"  ⚠ HIGH SEASONAL VARIATION: Summer consumption is")
                recs.append(f"    {seasonal_diff:.0f} kWh higher than winter.")
                recs.append(f"    This is typical of Egyptian summers (35-45°C) driving")
                recs.append(f"    heavy cooling loads. Budget an additional")
                recs.append(f"    {summer_cost - winter_cost:.2f} EGP/month for summer bills.")
                recs.append(f"    Actions to reduce summer peak:")
                recs.append(f"      - Set AC to 24-26°C instead of 18-20°C (saves ~30%)")
                recs.append(f"      - Use ceiling fans to supplement AC cooling")
                recs.append(f"      - Close shutters/curtains during peak sun hours (10am-4pm)")
                recs.append(f"      - Run high-consumption appliances (washing machine,")
                recs.append(f"        dishwasher) at night when ambient temperature is lower")
            elif seasonal_diff > 20:
                recs.append(f"  ℹ MODERATE SEASONAL VARIATION: Plan for higher bills")
                recs.append(f"    in summer months. Consider pre-cooling your home")
                recs.append(f"    before peak tariff hours if time-of-use pricing")
                recs.append(f"    becomes available in Egypt.")
            else:
                recs.append(f"  ✓ LOW SEASONAL VARIATION: Your consumption is")
                recs.append(f"    relatively stable year-round. Good energy habits.")
    recs.append("")

    # ── Recommendation 3: Benchmarking ────────────────────────────────────
    recs.append("RECOMMENDATION 3 — BENCHMARK vs EGYPTIAN AVERAGE")
    recs.append("-" * 40)
    recs.append(f"  Typical Egyptian household (200-400 kWh/month):")
    recs.append("")

    total_vs_eg = avg_monthly / EG_BENCHMARKS["TOTAL"] * 100
    recs.append(f"  Your average        : {avg_monthly:.1f} kWh/month")
    recs.append(f"  Egyptian average    : {EG_BENCHMARKS['TOTAL']:.1f} kWh/month")
    recs.append(f"  Your relative usage : {total_vs_eg:.0f}% of Egyptian average")
    recs.append("")

    if total_vs_eg > 150:
        recs.append(f"  ⚠ HIGH: Your consumption is {total_vs_eg-100:.0f}% above the Egyptian")
        recs.append(f"    household average. Key actions:")
        recs.append(f"      - Check fridge door seals and coil cleanliness")
        recs.append(f"        (a dirty fridge can use 25% more electricity)")
        recs.append(f"      - Replace appliances older than 10 years with")
        recs.append(f"        A+++ rated equivalents (savings: 40-60%)")
        recs.append(f"      - Install LED lighting throughout (saves 80% vs incandescent)")
    elif total_vs_eg > 110:
        recs.append(f"  ℹ ABOVE AVERAGE: Consider an energy audit to identify")
        recs.append(f"    the highest-consuming devices. Small behavioral changes")
        recs.append(f"    (standby mode elimination, shorter wash cycles) can")
        recs.append(f"    reduce consumption by 10-20% with no comfort loss.")
    elif total_vs_eg > 80:
        recs.append(f"  ✓ AVERAGE: Your consumption is within the typical Egyptian")
        recs.append(f"    household range. Maintain current habits.")
    else:
        recs.append(f"  ✓ EFFICIENT: Your consumption is below the Egyptian")
        recs.append(f"    household average. You are a low-consumption household.")

    recs.append("")

    # ── Per-appliance breakdown ────────────────────────────────────────────
    recs.append("PER-APPLIANCE MONTHLY AVERAGES")
    recs.append("-" * 40)
    for appliance, avg_kwh in appliance_monthly.items():
        bench = EG_BENCHMARKS.get(appliance, 0)
        pct   = avg_kwh / bench * 100 if bench > 0 else 0
        flag  = "⚠" if pct > 130 else ("✓" if pct < 90 else "ℹ")
        recs.append(f"  {flag} {appliance.replace('_',' '):<22}: "
                    f"{avg_kwh:.1f} kWh/month  (EG avg: {bench:.0f} kWh, "
                    f"you use {pct:.0f}%)")

    recs.append("")
    recs.append("POTENTIAL MONTHLY SAVINGS ACTIONS")
    recs.append("-" * 40)
    recs.append("  Action                              Est. Saving     EGP/month")
    recs.append("  " + "-"*60)
    current_cost = calc_monthly_cost_egp(avg_monthly)
    actions = [
        ("Reduce washing machine cycles by 2/week",  4.0),
        ("Raise fridge temperature by 2°C",           2.0),
        ("Set water heater timer (on-demand only)",   8.0),
        ("Insulate water heater tank",                5.0),
        ("Run appliances off-peak (9pm-6am)",         0.0),  # behavior only
    ]
    for action, kwh_save in actions:
        new_cost = calc_monthly_cost_egp(max(0, avg_monthly - kwh_save))
        saving   = current_cost - new_cost
        if kwh_save > 0:
            recs.append(f"  {action:<38}: -{kwh_save:.0f} kWh  {saving:.2f} EGP")
        else:
            recs.append(f"  {action:<38}: behavior  timing benefit")

    recs.append("")
    recs.append("="*65)
    recs.append("  NOTE: This analysis treats UK-DALE consumption patterns as a")
    recs.append("  proxy for Egyptian household behavior. Actual Egyptian consumption")
    recs.append("  patterns differ due to climate (35-45°C summer), appliance age,")
    recs.append("  and household size. Recommendations are indicative and should be")
    recs.append("  validated against actual smart meter readings.")
    recs.append("="*65)

    return "\n".join(recs)

# =============================================================================
#  PLOTS
# =============================================================================
def plot_weekly_consumption(weekly_df, building_id, out_dir):
    """Time series of weekly kWh and estimated cost per appliance."""
    appliances = [a for a in ["FRIDGE","WASHING_MACHINE","WATER_HEATER"]
                  if a in weekly_df.columns]
    if not appliances:
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"Weekly Energy Consumption & Estimated Cost\n"
                 f"Household: {building_id} (Simulated Egyptian Household)",
                 fontsize=13, fontweight="bold")

    colors = {"FRIDGE":"#3498db","WASHING_MACHINE":"#e67e22","WATER_HEATER":"#e74c3c"}
    x = np.arange(len(weekly_df))

    # Top: stacked kWh
    ax1 = axes[0]
    bottom = np.zeros(len(weekly_df))
    for ap in appliances:
        vals = weekly_df[ap].fillna(0).values
        ax1.bar(x, vals, bottom=bottom, label=ap.replace("_"," "),
                color=colors.get(ap,"#95a5a6"), alpha=0.85, width=0.9)
        bottom += vals
    ax1.set_ylabel("kWh / week", fontsize=11)
    ax1.set_title("Weekly Appliance Consumption", fontsize=11)
    ax1.legend(fontsize=9, loc="upper left")
    ax1.axhline(weekly_df[appliances].sum(axis=1).mean(),
                color="black", ls="--", lw=1, label="Weekly average")
    ax1.grid(axis="y", alpha=0.3)

    # Bottom: estimated monthly cost (annualised weekly → monthly)
    ax2 = axes[1]
    total_weekly = weekly_df[appliances].sum(axis=1)
    monthly_equiv = total_weekly * 4.33
    costs = monthly_equiv.apply(calc_monthly_cost_egp) / 4.33
    ax2.plot(x, costs, color="#8e44ad", lw=1.5, label="Est. weekly cost (EGP)")
    ax2.fill_between(x, costs, alpha=0.2, color="#8e44ad")
    ax2.axhline(costs.mean(), color="#8e44ad", ls="--", lw=1,
                label=f"Average: {costs.mean():.2f} EGP/week")
    ax2.set_ylabel("Estimated Cost (EGP/week)", fontsize=11)
    ax2.set_title("Weekly Cost Estimate at Egyptian Tariff Rates", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    # X-axis labels every 8 weeks
    tick_positions = list(range(0, len(weekly_df), 8))
    tick_labels = [weekly_df["week_start"].iloc[i] if i < len(weekly_df) else ""
                   for i in tick_positions]
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax1.set_xticks(tick_positions)

    plt.tight_layout()
    out = out_dir / f"weekly_consumption_{building_id}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] {out.name}")

def plot_tier_risk(monthly_summary, building_id, out_dir):
    """Bar chart showing monthly consumption vs tier boundaries."""
    fig, ax = plt.subplots(figsize=(12, 6))
    x     = np.arange(len(monthly_summary))
    kwh   = monthly_summary["total_kwh"].values
    tiers = [get_tier(k) for k in kwh]
    bar_colors = [TIER_COLORS[t] for t in tiers]

    ax.bar(x, kwh, color=bar_colors, edgecolor="white", width=0.7)

    # Draw tier boundaries
    for limit, label in zip(TIER_LIMITS, ["50","100","200","350","650"]):
        ax.axhline(limit, color="navy", ls="--", lw=0.8, alpha=0.5)
        ax.text(len(x)-0.5, limit+2, f"{label} kWh", fontsize=8,
                color="navy", ha="right")

    months = monthly_summary.index.tolist() if hasattr(monthly_summary.index,'month') \
             else list(range(len(monthly_summary)))
    ax.set_xticks(x)
    xlabels = monthly_summary.get("yearmonth", pd.Series(range(len(monthly_summary))))
    ax.set_xticklabels(xlabels.astype(str).tolist(), rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Total Monthly kWh", fontsize=11)
    ax.set_title(f"Monthly Consumption vs Egyptian Tariff Tiers\n{building_id}",
                 fontsize=12, fontweight="bold")

    # Legend
    patches = [mpatches.Patch(color=TIER_COLORS[i], label=TIER_LABELS[i])
               for i in range(len(TIER_COLORS))]
    ax.legend(handles=patches, fontsize=8, loc="upper right",
              title="Tariff Tier", title_fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = out_dir / f"tier_risk_{building_id}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] {out.name}")

def plot_benchmark(appliance_monthly_all, out_dir):
    """Grouped bar: per-building per-appliance vs Egyptian benchmark."""
    appliances = list(EG_BENCHMARKS.keys())[:-1]  # exclude TOTAL
    buildings  = list(appliance_monthly_all.keys())
    if not buildings: return

    x     = np.arange(len(appliances))
    width = 0.8 / (len(buildings) + 1)
    fig, ax = plt.subplots(figsize=(12, 7))

    palette = ["#3498db","#e67e22","#2ecc71","#e74c3c","#9b59b6"]
    for i, bld in enumerate(buildings):
        vals = [appliance_monthly_all[bld].get(ap, 0) for ap in appliances]
        offset = (i - len(buildings)/2) * width
        ax.bar(x + offset, vals, width, label=bld, color=palette[i%len(palette)],
               edgecolor="white", alpha=0.85)

    # Egyptian benchmark line
    bench_vals = [EG_BENCHMARKS.get(ap, 0) for ap in appliances]
    ax.plot(x, bench_vals, "ko--", lw=2, ms=8, label="Egyptian Average", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_"," ") for a in appliances], fontsize=11)
    ax.set_ylabel("Average kWh / month", fontsize=11)
    ax.set_title("Per-Appliance Consumption vs Egyptian Household Average",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = out_dir / "benchmark_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] {out.name}")

# =============================================================================
#  MAIN
# =============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  AI-DRIVEN POWER USAGE PREDICTION & OPTIMIZATION")
    print(f"  Egyptian Household Simulation — UK-DALE as Proxy Data")
    print(f"{'='*65}\n")

    print("  Loading models...")
    models = {}
    for appliance in ["FRIDGE", "WASHING_MACHINE", "WATER_HEATER"]:
        models[appliance] = load_model(appliance)

    print("\n  Loading UK-DALE weekly data...")
    ukdale_data = load_ukdale()
    if not ukdale_data:
        print("  [ERROR] No UK-DALE data found."); return

    # Collect all buildings
    buildings = set()
    for df in ukdale_data.values():
        buildings.update(df["house_id"].unique())
    buildings = sorted(buildings)
    print(f"\n  Buildings to simulate: {buildings}\n")

    all_monthly_rows = []
    appliance_monthly_all = {}

    for building in buildings:
        print(f"\n  {'='*55}")
        print(f"  Building: {building} → Simulated Egyptian Household")
        print(f"  {'='*55}")

        # Collect weekly data per appliance for this building
        bld_weekly = {}
        for appliance, df in ukdale_data.items():
            bld_df = df[df["house_id"] == building].copy()
            if len(bld_df) == 0: continue
            preds = predict(models[appliance], bld_df)
            bld_df["predicted_kwh"] = preds if preds is not None else bld_df["kwh_total"]
            bld_df["actual_kwh"]    = bld_df["kwh_total"]
            bld_weekly[appliance]   = bld_df.sort_values(["iso_year","iso_week"])

        if not bld_weekly:
            print(f"    [SKIP] No data for {building}"); continue

        # ── Weekly detail CSV ──────────────────────────────────────────────
        all_weeks = sorted(set.union(*[
            set(zip(df["iso_year"], df["iso_week"])) for df in bld_weekly.values()
        ]))

        weekly_rows = []
        for yr, wk in all_weeks:
            row = {"building_id": building, "iso_year": yr, "iso_week": wk}
            total_kwh = 0
            for ap, df in bld_weekly.items():
                mask = (df["iso_year"]==yr) & (df["iso_week"]==wk)
                if mask.any():
                    kwh = float(df.loc[mask, "actual_kwh"].values[0])
                    pred= float(df.loc[mask, "predicted_kwh"].values[0])
                    row[f"{ap}_actual_kwh"]    = round(kwh,  4)
                    row[f"{ap}_predicted_kwh"] = round(pred, 4)
                    total_kwh += kwh
                    if "week_start" not in row and "week_start" in df.columns:
                        row["week_start"] = df.loc[mask,"week_start"].values[0]
                        row["week_end"]   = df.loc[mask,"week_end"].values[0]
            row["total_actual_kwh"] = round(total_kwh, 4)
            # Weekly cost estimate (annualise to monthly then back)
            monthly_equiv = total_kwh * 4.33
            row["weekly_cost_egp"] = round(
                calc_monthly_cost_egp(monthly_equiv) / 4.33, 2)
            weekly_rows.append(row)

        weekly_df = pd.DataFrame(weekly_rows)
        weekly_out = OUTPUT_DIR / f"weekly_predictions_{building}.csv"
        weekly_df.to_csv(weekly_out, index=False)
        print(f"    [SAVED] {weekly_out.name}  ({len(weekly_df)} weeks)")

        # ── Monthly rollup ─────────────────────────────────────────────────
        # Group into approximate months by iso_year + approximate month
        # Use week_start to get calendar month
        if "week_start" in weekly_df.columns:
            weekly_df["yearmonth"] = pd.to_datetime(
                weekly_df["week_start"], errors="coerce").dt.to_period("M").astype(str)
        else:
            # Approximate: 4 weeks = 1 month
            weekly_df["yearmonth"] = weekly_df["iso_year"].astype(str) + "-W" + \
                                     ((weekly_df["iso_week"]-1)//4 + 1).astype(str).str.zfill(2)

        monthly_groups = weekly_df.groupby("yearmonth")

        monthly_rows = []
        ap_cols = {ap: f"{ap}_actual_kwh" for ap in bld_weekly}

        for ym, grp in monthly_groups:
            total_kwh  = float(grp["total_actual_kwh"].sum())
            cost_egp   = calc_monthly_cost_egp(total_kwh)
            tier_idx   = get_tier(total_kwh)
            tier_label = TIER_LABELS[tier_idx]
            next_lim   = TIER_LIMITS[tier_idx] if tier_idx < 5 else 9999
            headroom   = max(0, next_lim - total_kwh) if tier_idx < 5 else 0
            at_risk    = headroom < (next_lim * 0.15) if tier_idx < 5 else False

            row = {
                "building_id":   building,
                "yearmonth":     ym,
                "weeks_in_month":len(grp),
                "total_kwh":     round(total_kwh, 2),
                "total_cost_egp":round(cost_egp,  2),
                "tariff_tier":   tier_label.replace("\n"," "),
                "headroom_kwh":  round(headroom, 1),
                "tier_risk":     "HIGH" if at_risk else "LOW",
            }
            for ap, col in ap_cols.items():
                if col in grp.columns:
                    row[f"{ap}_kwh"] = round(float(grp[col].sum()), 2)
            monthly_rows.append(row)

        monthly_df = pd.DataFrame(monthly_rows)
        monthly_out = OUTPUT_DIR / f"monthly_summary_{building}.csv"
        monthly_df.to_csv(monthly_out, index=False)
        print(f"    [SAVED] {monthly_out.name}  ({len(monthly_df)} months)")

        # Print monthly summary
        print(f"\n    {'Month':<12} {'kWh':>8} {'Cost(EGP)':>10} "
              f"{'Tier':<22} {'Risk':<6}")
        print(f"    {'-'*65}")
        for _, r in monthly_df.iterrows():
            print(f"    {r['yearmonth']:<12} {r['total_kwh']:>8.1f} "
                  f"{r['total_cost_egp']:>10.2f} "
                  f"{r['tariff_tier']:<22} {r['tier_risk']:<6}")

        # ── Appliance monthly averages for recommendations ─────────────────
        appliance_monthly = {}
        for ap in bld_weekly:
            col = f"{ap}_kwh"
            if col in monthly_df.columns:
                appliance_monthly[ap] = float(monthly_df[col].mean())

        appliance_monthly_all[building] = appliance_monthly

        # Enhance monthly_df with month column for seasonal analysis
        try:
            monthly_df["month"] = pd.to_datetime(
                monthly_df["yearmonth"] + "-01", errors="coerce").dt.month
        except:
            pass

        # ── Recommendations ────────────────────────────────────────────────
        rec_text = generate_recommendations(
            building, monthly_df, appliance_monthly)
        rec_out  = OUTPUT_DIR / f"recommendations_{building}.txt"
        with open(rec_out, "w", encoding="utf-8") as f:
            f.write(rec_text)
        print(f"\n    [SAVED] {rec_out.name}")
        print(f"\n{rec_text}")

        # ── Plots ──────────────────────────────────────────────────────────
        # For weekly consumption plot, merge appliance columns
        plot_weekly_df = weekly_df.copy()
        for ap in bld_weekly:
            col = f"{ap}_actual_kwh"
            if col in plot_weekly_df.columns:
                plot_weekly_df[ap] = plot_weekly_df[col]

        plot_weekly_consumption(plot_weekly_df, building, OUTPUT_DIR)
        plot_tier_risk(monthly_df, building, OUTPUT_DIR)

        # Accumulate for master summary
        for _, r in monthly_df.iterrows():
            all_monthly_rows.append({
                "building_id":   building,
                "yearmonth":     r["yearmonth"],
                "total_kwh":     r["total_kwh"],
                "total_cost_egp":r["total_cost_egp"],
                "tariff_tier":   r["tariff_tier"],
                "tier_risk":     r["tier_risk"],
                **{k: r.get(k,0) for k in [f"{ap}_kwh" for ap in bld_weekly]},
            })

    # ── Benchmark comparison plot ──────────────────────────────────────────
    if appliance_monthly_all:
        plot_benchmark(appliance_monthly_all, OUTPUT_DIR)

    # ── Master cost report ─────────────────────────────────────────────────
    if all_monthly_rows:
        master_df = pd.DataFrame(all_monthly_rows)
        master_df.to_csv(OUTPUT_DIR / "egypt_cost_report.csv", index=False)
        print(f"\n[SAVED] egypt_cost_report.csv")

        print(f"\n\n{'='*65}")
        print(f"  SUMMARY — ALL BUILDINGS")
        print(f"{'='*65}")
        print(f"\n  {'Building':<25} {'Avg kWh/month':>14} {'Avg Cost (EGP)':>15} "
              f"{'vs EG Avg':>10}")
        print(f"  {'-'*70}")
        for bld in buildings:
            bld_rows = master_df[master_df["building_id"]==bld]
            if len(bld_rows)==0: continue
            avg_kwh  = bld_rows["total_kwh"].mean()
            avg_cost = bld_rows["total_cost_egp"].mean()
            vs_eg    = avg_kwh / EG_BENCHMARKS["TOTAL"] * 100
            print(f"  {bld:<25} {avg_kwh:>14.1f} {avg_cost:>15.2f} "
                  f"{vs_eg:>9.0f}%")

    print(f"\n{'='*65}")
    print(f"  COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    run()
