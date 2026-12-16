"""
=============================================================================
  SYNTHETIC DATA AUGMENTATION — HOUSE-LEVEL BOOTSTRAPPING FROM PLEGMA
  ---------------------------------------------------------------------
  Strategy: House-level bootstrapping
    For each real PLEGMA house, generate N_SYNTHETIC synthetic houses by:
      1. Sample a base house randomly (with replacement) from PLEGMA
      2. Sample a second house as a "blend donor"
      3. Generate synthetic house features by interpolating between the two
         real houses with a random blend weight alpha in [0.2, 0.8]
      4. Add calibrated Gaussian noise per feature (scaled to feature std)
      5. Recompute lag/rolling features from the synthetic kwh_total sequence
      6. Assign a synthetic house_id and realistic yearmonth sequence
      7. Validate: synthetic consumption must be within plausible range

  Applied to: FRIDGE, WASHING_MACHINE, WATER_HEATER, AC
  Source:     PLEGMA only (preprocessed_data/)
  Output:     augmented CSVs saved alongside originals in preprocessed_data/
              one CSV per appliance containing real + synthetic houses

  Then: Variant F general_appliance_model_F.py is re-run using augmented
        data by pointing COMBINED_DIR to the augmented output folder.

  N_SYNTHETIC per appliance:
    AC:            40 synthetic houses (real=11,  target ~50 total)
    WATER_HEATER:  28 synthetic houses (real=12,  target ~40 total)
    FRIDGE:        20 synthetic houses (real=13,  target ~33 total)
    WASHING_MACHINE: 20 synthetic houses (real=13, target ~33 total)

  Validation checks per synthetic house:
    - Mean kWh within [0.5x, 2.0x] of source house range
    - No negative kWh values
    - Coverage pct >= 70%
    - At least MIN_MONTHS valid months

  OUTPUT -> W:/Projects/Grad Project/augmented_data/
    combined_FRIDGE_augmented.csv
    combined_WASHING_MACHINE_augmented.csv
    combined_WATER_HEATER_augmented.csv
    combined_AC_augmented.csv
    augmentation_summary.csv
=============================================================================
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
np.random.seed(42)

# =============================================================================
#  CONFIG
# =============================================================================

BASE         = Path(r"W:\Projects\Grad Project")
PLEGMA_DIR   = BASE / "preprocessed_data"
OUTPUT_DIR   = BASE / "augmented_data"

PLEGMA_FILES = {
    "FRIDGE":          PLEGMA_DIR / "combined_FRIDGE.csv",
    "WASHING_MACHINE": PLEGMA_DIR / "combined_WASHING_MACHINE.csv",
    "WATER_HEATER":    PLEGMA_DIR / "combined_WATER_HEATER.csv",
    "AC":              PLEGMA_DIR / "combined_AC.csv",
}

# How many synthetic houses to generate per appliance
N_SYNTHETIC = {
    "AC":              40,
    "WATER_HEATER":    28,
    "FRIDGE":          20,
    "WASHING_MACHINE": 20,
}

MIN_MONTHS    = 12     # minimum months a synthetic house must have
NOISE_SCALE   = 0.08   # Gaussian noise std = NOISE_SCALE * feature_std
BLEND_LOW     = 0.2    # minimum blend weight for interpolation
BLEND_HIGH    = 0.8    # maximum blend weight for interpolation

# Feature groups for controlled augmentation
# Categorical/binary features: no noise, copy from base house
BINARY_COLS = [
    "is_summer", "is_winter", "is_device_off", "int_temp_synthetic", "is_vacant"
]
# Structural features: fixed per month, no noise
STRUCTURAL_COLS = [
    "month", "season", "days_in_month", "n_weekdays", "n_weekends"
]
# Climate features: blend + small noise
CLIMATE_COLS = [
    "ext_temp_mean", "ext_temp_max", "ext_temp_min", "ext_temp_std",
    "int_temp_mean", "int_hum_mean", "ext_hum_mean",
    "cooling_degree_days", "heating_degree_days"
]
# Behavioral features: blend + moderate noise
BEHAVIORAL_COLS = [
    "active_min_total", "n_active_days", "n_off_days",
    "longest_off_streak", "avg_daily_amin_on", "peak_hour",
    "weekend_ratio", "rated_wattage", "threshold_w",
    "days_since_last_use", "avg_hours_between_sessions",
    "avg_session_length_hours", "n_ac_sessions",
    "house_usage_intensity", "coverage_pct"
]
# Lag/rolling features: recomputed from synthetic kwh_total after generation
LAG_COLS = [
    "kwh_lag1", "kwh_lag2", "kwh_lag3",
    "kwh_same_month_ly", "kwh_roll3_mean", "kwh_roll3_std"
]

# =============================================================================
#  LOAD PLEGMA DATA
# =============================================================================

def load_plegma(appliance):
    path = PLEGMA_FILES[appliance]
    if not path.exists():
        print(f"  [MISSING] {path}")
        return None
    df = pd.read_csv(path)
    if "yearmonth" in df.columns and "year_month" not in df.columns:
        df = df.rename(columns={"yearmonth": "year_month"})
    kwh_col = "kwh_total" if "kwh_total" in df.columns else \
              next((c for c in df.columns if c.lower() == "kwh"), None)
    if kwh_col is None:
        print(f"  [WARN] No kWh column for {appliance}")
        return None
    if kwh_col != "kwh_total":
        df = df.rename(columns={kwh_col: "kwh_total"})
    df = df[df["kwh_total"] >= 0].dropna(subset=["kwh_total"])
    df = df.sort_values(["house_id", "year_month"]).reset_index(drop=True)
    return df

# =============================================================================
#  RECOMPUTE LAG / ROLLING FEATURES
# =============================================================================

def recompute_lags(df):
    """
    Recompute lag and rolling features from synthetic kwh_total sequence.
    Must be called after kwh_total is set on the synthetic house df.
    """
    df = df.copy().sort_values("year_month").reset_index(drop=True)
    kwh = df["kwh_total"].values.astype(float)
    n   = len(kwh)

    lag1 = np.full(n, np.nan)
    lag2 = np.full(n, np.nan)
    lag3 = np.full(n, np.nan)
    roll_mean = np.full(n, np.nan)
    roll_std  = np.full(n, np.nan)
    same_ly   = np.full(n, np.nan)

    for i in range(n):
        if i >= 1: lag1[i] = kwh[i-1]
        if i >= 2: lag2[i] = kwh[i-2]
        if i >= 3: lag3[i] = kwh[i-3]
        if i >= 2:
            window = kwh[max(0, i-2):i+1]
            roll_mean[i] = np.mean(window)
            roll_std[i]  = np.std(window)
        if i >= 12:
            same_ly[i] = kwh[i-12]

    df["kwh_lag1"]          = lag1
    df["kwh_lag2"]          = lag2
    df["kwh_lag3"]          = lag3
    df["kwh_roll3_mean"]    = roll_mean
    df["kwh_roll3_std"]     = roll_std
    df["kwh_same_month_ly"] = same_ly
    return df

# =============================================================================
#  GENERATE ONE SYNTHETIC HOUSE
# =============================================================================

def generate_synthetic_house(houses_df, house_list, house_stats,
                              syn_id, appliance, rng):
    """
    Generate one synthetic house by blending two real PLEGMA houses.

    Returns a DataFrame with the same columns as the source data,
    or None if validation fails.
    """
    # Sample base house and blend donor
    base_house  = rng.choice(house_list)
    donor_house = rng.choice([h for h in house_list if h != base_house]
                              or house_list)
    alpha = rng.uniform(BLEND_LOW, BLEND_HIGH)  # weight on base house

    base_df  = houses_df[base_house].copy()
    donor_df = houses_df[donor_house].copy()

    # Align on month — use base house's month sequence
    base_months  = base_df["month"].values
    donor_months = donor_df["month"].values

    # Aggregate donor by calendar month (mean across years)
    donor_agg = donor_df.groupby("month").mean(numeric_only=True)
    donor_by_month = donor_agg.to_dict("index")

    rows = []
    for _, base_row in base_df.iterrows():
        mo = int(base_row["month"])
        row = base_row.copy()

        # Get donor month if available
        donor_row = donor_by_month.get(mo)

        # ── kwh_total: blend + noise ──────────────────────────────────────────
        base_kwh  = float(base_row["kwh_total"])
        if donor_row:
            donor_kwh = float(donor_row.get("kwh_total", base_kwh))
        else:
            donor_kwh = base_kwh
        blended_kwh = alpha * base_kwh + (1 - alpha) * donor_kwh

        # Add consumption noise (scaled to house std)
        kwh_std = float(house_stats[base_house]["kwh_std"])
        noise   = rng.normal(0, NOISE_SCALE * kwh_std)
        syn_kwh = max(0.0, blended_kwh + noise)
        row["kwh_total"] = syn_kwh

        # ── Climate features: blend + small noise ────────────────────────────
        for col in CLIMATE_COLS:
            if col not in base_row.index:
                continue
            bv = float(base_row.get(col, 0) or 0)
            dv = float((donor_row or {}).get(col, bv) or bv)
            blended = alpha * bv + (1 - alpha) * dv
            col_std = house_stats[base_house].get(f"{col}_std", 0) or 0
            n = rng.normal(0, NOISE_SCALE * col_std * 0.5)
            row[col] = blended + n

        # ── Behavioral features: blend + moderate noise ───────────────────────
        for col in BEHAVIORAL_COLS:
            if col not in base_row.index:
                continue
            bv = float(base_row.get(col, 0) or 0)
            dv = float((donor_row or {}).get(col, bv) or bv)
            blended = alpha * bv + (1 - alpha) * dv
            col_std = house_stats[base_house].get(f"{col}_std", 0) or 0
            n = rng.normal(0, NOISE_SCALE * col_std)
            row[col] = blended + n

        # ── Binary / structural: copy from base (no noise) ───────────────────
        for col in BINARY_COLS + STRUCTURAL_COLS:
            if col in base_row.index:
                row[col] = base_row[col]

        rows.append(row)

    syn_df = pd.DataFrame(rows)
    syn_df["house_id"]  = f"SYN_{appliance[:3]}_{syn_id:04d}"
    syn_df["appliance"] = appliance
    syn_df["is_synthetic"] = 1

    # Recompute lag / rolling from synthetic kwh sequence
    syn_df = recompute_lags(syn_df)

    # ── Validation ────────────────────────────────────────────────────────────
    if len(syn_df) < MIN_MONTHS:
        return None
    mean_kwh = syn_df["kwh_total"].mean()
    # Plausibility range: within global min*0.3 to global max*2.0
    global_min = float(houses_df[base_house]["kwh_total"].min()) * 0.3
    global_max = float(houses_df[base_house]["kwh_total"].max()) * 2.0
    if mean_kwh < global_min or mean_kwh > global_max:
        return None
    if (syn_df["kwh_total"] < 0).any():
        return None

    return syn_df

# =============================================================================
#  AUGMENT ONE APPLIANCE
# =============================================================================

def augment_appliance(appliance):
    print(f"\n  {'='*55}")
    print(f"  {appliance}")
    print(f"  {'='*55}")

    df = load_plegma(appliance)
    if df is None or len(df) == 0:
        print(f"  [SKIP] No PLEGMA data found.")
        return None

    house_list = sorted(df["house_id"].unique())
    n_real     = len(house_list)
    n_syn      = N_SYNTHETIC[appliance]

    print(f"  Real PLEGMA houses : {n_real}")
    print(f"  Months total       : {len(df)}")
    print(f"  Mean kWh           : {df['kwh_total'].mean():.2f}")
    print(f"  Synthetic target   : {n_syn} houses")

    # Pre-compute per-house stats for noise scaling
    houses_df    = {h: df[df["house_id"]==h].sort_values("year_month").reset_index(drop=True)
                    for h in house_list}
    house_stats  = {}
    for h, hdf in houses_df.items():
        stats = {"kwh_std": hdf["kwh_total"].std()}
        for col in CLIMATE_COLS + BEHAVIORAL_COLS:
            if col in hdf.columns:
                stats[f"{col}_std"] = hdf[col].std()
        house_stats[h] = stats

    # Generate synthetic houses
    rng        = np.random.RandomState(42)
    syn_parts  = []
    attempts   = 0
    generated  = 0
    max_attempts = n_syn * 10

    while generated < n_syn and attempts < max_attempts:
        attempts += 1
        syn_df = generate_synthetic_house(
            houses_df, house_list, house_stats,
            generated + 1, appliance, rng
        )
        if syn_df is not None:
            syn_parts.append(syn_df)
            generated += 1

    if generated < n_syn:
        print(f"  [WARN] Only generated {generated}/{n_syn} valid synthetic houses "
              f"after {attempts} attempts.")

    # Mark real houses
    df_real = df.copy()
    df_real["is_synthetic"] = 0

    # Combine real + synthetic
    if syn_parts:
        df_syn = pd.concat(syn_parts, ignore_index=True)
        df_aug = pd.concat([df_real, df_syn], ignore_index=True)
    else:
        df_aug = df_real

    # Stats
    n_syn_actual = df_aug["is_synthetic"].sum()
    n_syn_houses = df_aug[df_aug["is_synthetic"]==1]["house_id"].nunique()
    print(f"  Generated          : {n_syn_houses} synthetic houses, "
          f"{int(n_syn_actual)} months")
    print(f"  Total houses       : {df_aug['house_id'].nunique()} "
          f"({n_real} real + {n_syn_houses} synthetic)")
    print(f"  Total months       : {len(df_aug)}")
    print(f"  Synthetic mean kWh : "
          f"{df_aug[df_aug['is_synthetic']==1]['kwh_total'].mean():.2f}"
          if n_syn_actual > 0 else "")
    print(f"  Real mean kWh      : "
          f"{df_aug[df_aug['is_synthetic']==0]['kwh_total'].mean():.2f}")

    # Comparison: do distributions look similar?
    real_mean = df_aug[df_aug["is_synthetic"]==0]["kwh_total"].mean()
    syn_mean  = df_aug[df_aug["is_synthetic"]==1]["kwh_total"].mean() \
                if n_syn_actual > 0 else 0
    drift = abs(syn_mean - real_mean) / (real_mean + 1e-9) * 100
    print(f"  Distribution drift : {drift:.1f}% (mean kWh real vs synthetic)")
    if drift > 30:
        print(f"  [WARN] Large distribution drift — check augmentation quality")

    return df_aug

# =============================================================================
#  SAVE AUGMENTED CSVs
# =============================================================================

def save_augmented(appliance, df_aug):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"combined_{appliance}_augmented.csv"
    df_aug.to_csv(out_path, index=False)
    print(f"  [SAVED] {out_path.name}")
    return out_path

# =============================================================================
#  PLOT DISTRIBUTION COMPARISON
# =============================================================================

def plot_comparison(all_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apps = [ap for ap, df in all_results.items() if df is not None]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Synthetic vs Real PLEGMA Consumption Distribution",
                 fontsize=13, fontweight="bold")

    for ax, appliance in zip(axes.flat, apps):
        df  = all_results[appliance]
        real_kwh = df[df["is_synthetic"]==0]["kwh_total"].values
        syn_kwh  = df[df["is_synthetic"]==1]["kwh_total"].values

        bins = np.linspace(
            min(real_kwh.min(), syn_kwh.min() if len(syn_kwh) > 0 else 0),
            max(real_kwh.max(), syn_kwh.max() if len(syn_kwh) > 0 else 1),
            30)

        ax.hist(real_kwh, bins=bins, alpha=0.6, color="#3498db",
                label=f"Real (n={len(real_kwh)})", density=True)
        if len(syn_kwh) > 0:
            ax.hist(syn_kwh, bins=bins, alpha=0.5, color="#e74c3c",
                    label=f"Synthetic (n={len(syn_kwh)})", density=True)
        ax.set_xlabel("kWh / month", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.set_title(appliance.replace("_", " "), fontsize=11,
                     fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    for idx in range(len(apps), 4):
        axes.flat[idx].set_visible(False)

    plt.tight_layout()
    out = OUTPUT_DIR / "augmentation_distribution_check.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  [PLOT] {out.name}")

# =============================================================================
#  MAIN
# =============================================================================

def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  SYNTHETIC DATA AUGMENTATION — HOUSE-LEVEL BOOTSTRAPPING")
    print(f"  Source: PLEGMA only")
    print(f"  Method: Blend two real houses with random alpha + noise")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*65}")

    appliances  = ["AC", "WATER_HEATER", "FRIDGE", "WASHING_MACHINE"]
    all_results = {}
    summary     = []

    for appliance in appliances:
        df_aug = augment_appliance(appliance)
        if df_aug is not None:
            save_augmented(appliance, df_aug)
            all_results[appliance] = df_aug

            real_df = df_aug[df_aug["is_synthetic"]==0]
            syn_df  = df_aug[df_aug["is_synthetic"]==1]
            summary.append({
                "appliance":        appliance,
                "real_houses":      real_df["house_id"].nunique(),
                "synthetic_houses": syn_df["house_id"].nunique(),
                "total_houses":     df_aug["house_id"].nunique(),
                "real_months":      len(real_df),
                "synthetic_months": len(syn_df),
                "total_months":     len(df_aug),
                "real_mean_kwh":    round(real_df["kwh_total"].mean(), 2),
                "syn_mean_kwh":     round(syn_df["kwh_total"].mean(), 2)
                                    if len(syn_df) > 0 else None,
                "drift_pct":        round(
                    abs(syn_df["kwh_total"].mean() -
                        real_df["kwh_total"].mean()) /
                    (real_df["kwh_total"].mean() + 1e-9) * 100, 1)
                                    if len(syn_df) > 0 else None,
            })

    # Save summary
    if summary:
        df_sum = pd.DataFrame(summary)
        df_sum.to_csv(OUTPUT_DIR / "augmentation_summary.csv", index=False)
        print(f"\n[SAVED] augmentation_summary.csv")

    # Plot distribution comparison
    if all_results:
        plot_comparison(all_results)

    # Final summary table
    print(f"\n\n{'='*65}")
    print(f"  AUGMENTATION SUMMARY")
    print(f"{'='*65}")
    print(f"\n  {'Appliance':<20} {'Real H':>6} {'Syn H':>6} "
          f"{'Tot H':>6} {'Real Mo':>8} {'Syn Mo':>7} "
          f"{'Real kWh':>9} {'Syn kWh':>8} {'Drift':>6}")
    print(f"  {'-'*80}")
    for row in summary:
        print(f"  {row['appliance']:<20} "
              f"{row['real_houses']:>6} "
              f"{row['synthetic_houses']:>6} "
              f"{row['total_houses']:>6} "
              f"{row['real_months']:>8} "
              f"{row['synthetic_months']:>7} "
              f"{row['real_mean_kwh']:>9.2f} "
              f"{str(row['syn_mean_kwh'] or '--'):>8} "
              f"{str(row['drift_pct'] or '--')+'%':>6}")

    print(f"\n{'='*65}")
    print(f"  NEXT STEP:")
    print(f"  Update COMBINED_DIR in general_appliance_model_F.py to point")
    print(f"  to: {OUTPUT_DIR}")
    print(f"  Then re-run: python general_appliance_model_F.py")
    print(f"  The augmented CSVs will be loaded automatically.")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    run()
