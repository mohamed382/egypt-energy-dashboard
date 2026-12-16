"""
=============================================================================
  REFIT GENERALIZATION TEST
  -------------------------
  Loads trained Plegma models and runs them on REFIT preprocessed data.
  This tests whether the model learned genuine appliance behavior patterns
  or just memorized Plegma-specific patterns.

  INPUT  : refit_preprocessed/combined_<appliance>_refit.csv
           model_results/models/model_<appliance>.pkl

  OUTPUT : refit_results/
               predictions_<appliance>_refit.csv
               plot_<appliance>_refit.png
               generalization_summary.csv
=============================================================================
"""

import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

REFIT_DIR  = Path("refit_preprocessed")
MODELS_DIR = Path("model_results/models")
OUTPUT_DIR = Path("refit_results")

MAPE_MIN_KWH = 0.5   # same threshold used in Plegma evaluation

# =============================================================================
#  LOAD MODEL
# =============================================================================

def load_model(canonical: str) -> dict | None:
    path = MODELS_DIR / f"model_{canonical}.pkl"
    if not path.exists():
        print(f"  [SKIP] No model found: {path}")
        return None
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle


# =============================================================================
#  PREPARE FEATURES
# =============================================================================

def prepare_X(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """
    Align REFIT features to the exact columns the Plegma model was trained on.
    Missing columns filled with house-level or global medians.
    Extra columns (socio etc) dropped.
    """
    feat_cols   = bundle["feat_cols"]
    scaler      = bundle["scaler"]
    medians     = bundle["medians"]
    house_means = bundle.get("house_means", {})

    X = df.reindex(columns=feat_cols).copy()

    # Fix 1: house-level lag imputation
    lag_cols = [c for c in feat_cols if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]
    if "house_id" in df.columns and house_means:
        for col in lag_cols:
            for hid, hmean in house_means.items():
                # REFIT houses are new — use REFIT house's own mean for cold start
                pass  # handled below via REFIT house means

    # For REFIT houses not in training, use per-REFIT-house mean for lag NaNs
    if "house_id" in df.columns:
        refit_house_means = df.groupby("house_id")["kwh_total"].mean().to_dict() \
                            if "kwh_total" in df.columns else {}
        for col in lag_cols:
            for hid, hmean in refit_house_means.items():
                mask = (df["house_id"] == hid) & X[col].isna()
                X.loc[mask, col] = hmean

    # Fill remaining NaNs with Plegma training medians
    X = X.fillna(medians)
    return scaler.transform(X)


# =============================================================================
#  PREDICT
# =============================================================================

def predict(bundle: dict, X: np.ndarray) -> np.ndarray:
    if bundle["is_two_stage"]:
        clf = bundle["classifier"]
        reg = bundle["regressor"]
        will_use = clf.predict(X)
        preds = np.zeros(len(X))
        if will_use.sum() > 0:
            preds[will_use == 1] = np.clip(reg.predict(X[will_use == 1]), 0, None)
        return preds
    else:
        return np.clip(bundle["model"].predict(X), 0, None)


# =============================================================================
#  METRICS
# =============================================================================

def compute_metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true >= MAPE_MIN_KWH
    if mask.sum() > 0:
        mape_vals = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]) * 100
        mean_mape = float(np.mean(mape_vals))
        med_mape  = float(np.median(mape_vals))
        w20 = float((mape_vals <= 20).mean() * 100)
        w30 = float((mape_vals <= 30).mean() * 100)
        w50 = float((mape_vals <= 50).mean() * 100)
        n   = mask.sum()
    else:
        mean_mape = med_mape = w20 = w30 = w50 = np.nan
        n = 0

    print(f"  {label:<30} MAE={mae:.3f}  RMSE={rmse:.3f}")
    print(f"  {'':30} MeanMAPE={mean_mape:.1f}%  MedMAPE={med_mape:.1f}%  "
          f"W20={w20:.1f}%  W30={w30:.1f}%  (n={n})")
    return mae, rmse, mean_mape, med_mape, w20, w30, w50


# =============================================================================
#  PLOT
# =============================================================================

def plot_results(df, y_true, y_pred, canonical, mae, med_mape, output_dir):
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    fig.suptitle(
        f"{canonical} — Plegma Model on REFIT Data (Generalization Test)\n"
        f"MAE={mae:.3f} kWh  |  Median MAPE={med_mape:.1f}%  "
        f"(rows ≥ {MAPE_MIN_KWH} kWh)\n"
        f"Model trained on Plegma (Greece 2022-23) | Tested on REFIT (UK 2013-15)",
        fontsize=11, fontweight="bold"
    )

    houses   = df["house_id"].values
    months   = df["yearmonth"].astype(str).values
    unique_h = sorted(set(houses))
    colors   = plt.cm.tab20(np.linspace(0, 1, len(unique_h)))
    hcolor   = {h: colors[i] for i, h in enumerate(unique_h)}

    ax1 = axes[0]
    for h in unique_h:
        mask = houses == h
        ax1.scatter(y_true[mask], y_pred[mask], label=h.replace("REFIT_",""),
                    color=hcolor[h], alpha=0.7, s=50, edgecolors="white")
    max_val = max(y_true.max(), y_pred.max()) * 1.05
    ax1.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Perfect")
    ax1.set_xlabel("Actual kWh")
    ax1.set_ylabel("Predicted kWh")
    ax1.set_title("Scatter: Actual vs Predicted (each dot = one test month)")
    ax1.legend(fontsize=7, ncol=4, loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    sort_idx = np.argsort(y_true)
    x, w = np.arange(len(sort_idx)), 0.4
    ax2.bar(x - w/2, y_true[sort_idx], w, label="Actual",    color="steelblue", alpha=0.8)
    ax2.bar(x + w/2, y_pred[sort_idx], w, label="Predicted", color="coral",     alpha=0.8)
    labels = [f"{houses[i].replace('REFIT_House_','H')}\n{months[i][2:]}"
              for i in sort_idx]
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=5, rotation=45, ha="right")
    ax2.set_xlabel("Test samples (sorted by actual kWh)")
    ax2.set_ylabel("kWh")
    ax2.set_title("Bar: Actual vs Predicted per REFIT house-month")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = output_dir / f"plot_{canonical}_refit.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved -> {out.name}")


# =============================================================================
#  COMPARE WITH PLEGMA RESULTS
# =============================================================================

def print_comparison(canonical, plegma_stats, refit_stats):
    print(f"\n  {'Metric':<15} {'Plegma (test)':>15} {'REFIT (unseen)':>16} {'Gap':>8}")
    print(f"  {'-'*56}")
    metrics = [
        ("MAE kWh",   plegma_stats[0], refit_stats[0], False),
        ("MedMAPE%",  plegma_stats[3], refit_stats[3], False),
        ("W30%",      plegma_stats[5], refit_stats[5], True),
    ]
    for label, plegma_val, refit_val, higher_is_better in metrics:
        gap   = refit_val - plegma_val
        arrow = "▲" if (higher_is_better and gap > 0) or (not higher_is_better and gap < 0) \
                else "▼"
        print(f"  {label:<15} {plegma_val:>15.1f} {refit_val:>16.1f} {gap:>+7.1f} {arrow}")


# =============================================================================
#  MAIN
# =============================================================================

# Known Plegma test results for comparison (Run 4 — best run)
PLEGMA_RESULTS = {
    "FRIDGE":          (2.537, None, None, 8.5,  None, 80.6, None),
    "WASHING_MACHINE": (1.108, None, None, 22.9, None, 61.1, None),
}

def run_generalization_test():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    refit_files = sorted(REFIT_DIR.glob("combined_*_refit.csv"))
    if not refit_files:
        print(f"[ERROR] No REFIT files in {REFIT_DIR}. Run refit_preprocessing.py first.")
        return

    print(f"\n{'='*70}")
    print(f"  REFIT GENERALIZATION TEST")
    print(f"  Model: trained on Plegma (Greece 2022-23)")
    print(f"  Test : REFIT (UK 2013-15) — never seen during training")
    print(f"{'='*70}")

    all_results = []

    for refit_file in refit_files:
        canonical = refit_file.stem.replace("combined_","").replace("_refit","")

        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {canonical}")
        print(f"{'='*70}")

        bundle = load_model(canonical)
        if bundle is None:
            continue

        df = pd.read_csv(refit_file)
        df["yearmonth"] = df["yearmonth"].astype(str)
        df = df.dropna(subset=["kwh_total"])

        print(f"  REFIT houses : {sorted(df['house_id'].unique())}")
        print(f"  REFIT months : {len(df)}")

        X      = prepare_X(df, bundle)
        y_true = df["kwh_total"].values.astype(float)
        y_pred = predict(bundle, X)

        print(f"\n  REFIT generalization metrics:")
        mae, rmse, mean_mape, med_mape, w20, w30, w50 = compute_metrics(
            y_true, y_pred, label=f"{canonical} (REFIT)"
        )

        # Breakdown within-threshold
        mask = y_true >= MAPE_MIN_KWH
        print(f"  Within 20%: {w20:.1f}% | Within 30%: {w30:.1f}% | Within 50%: {w50:.1f}%")
        print(f"  Valid rows (>={MAPE_MIN_KWH} kWh): {mask.sum()} / {len(df)}")

        # Compare with Plegma
        if canonical in PLEGMA_RESULTS:
            print(f"\n  Comparison with Plegma test set:")
            print_comparison(canonical, PLEGMA_RESULTS[canonical],
                             (mae, rmse, mean_mape, med_mape, w20, w30, w50))

        # Per-house breakdown
        print(f"\n  Per-house breakdown:")
        print(f"  {'House':<20} {'Months':>7} {'MAE':>8} {'MedMAPE%':>10} {'W30%':>7}")
        print(f"  {'-'*20} {'-'*7} {'-'*8} {'-'*10} {'-'*7}")
        for hid, group in df.groupby("house_id"):
            hidx  = df["house_id"] == hid
            ht    = y_true[hidx.values]
            hp    = y_pred[hidx.values]
            hmask = ht >= MAPE_MIN_KWH
            h_mae = mean_absolute_error(ht, hp)
            if hmask.sum() > 0:
                hm  = np.abs((ht[hmask] - hp[hmask]) / ht[hmask]) * 100
                hmed = np.median(hm)
                hw30 = (hm <= 30).mean() * 100
            else:
                hmed = hw30 = np.nan
            print(f"  {str(hid):<20} {len(group):>7} {h_mae:>8.3f} "
                  f"{hmed:>9.1f}% {hw30:>6.1f}%")

        # Save predictions
        result_df = df[["house_id","appliance","yearmonth","is_vacant"]].copy()
        result_df["actual_kwh"]     = y_true
        result_df["predicted_kwh"]  = y_pred.round(4)
        row_mape = np.where(
            y_true >= MAPE_MIN_KWH,
            np.abs((y_true - y_pred) / y_true) * 100, np.nan)
        result_df["mape_pct"] = np.round(row_mape, 1)

        pred_path = OUTPUT_DIR / f"predictions_{canonical}_refit.csv"
        result_df.to_csv(pred_path, index=False)
        print(f"\n  Predictions saved -> {pred_path.name}")

        plot_results(df, y_true, y_pred, canonical, mae, med_mape, OUTPUT_DIR)

        all_results.append({
            "appliance"      : canonical,
            "n_refit_houses" : df["house_id"].nunique(),
            "n_refit_months" : len(df),
            "mae_kwh"        : round(mae, 4),
            "rmse_kwh"       : round(rmse, 4),
            "mean_mape_pct"  : round(mean_mape, 1),
            "median_mape_pct": round(med_mape, 1),
            "within_30_pct"  : round(w30, 1),
            "plegma_w30_pct" : PLEGMA_RESULTS.get(canonical, (None,)*7)[5],
        })

    if all_results:
        summary = pd.DataFrame(all_results)
        summary.to_csv(OUTPUT_DIR / "generalization_summary.csv", index=False)

        print(f"\n\n{'='*70}")
        print(f"  GENERALIZATION SUMMARY")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<20} {'Houses':>7} {'Months':>7} {'MAE':>8} "
              f"{'MedMAPE':>9} {'W30%':>7} {'Plegma W30%':>12}")
        print(f"  {'-'*76}")
        for r in all_results:
            verdict = "GENERALIZES" if r["within_30_pct"] >= 50 else "POOR"
            print(f"  {r['appliance']:<20} {r['n_refit_houses']:>7} "
                  f"{r['n_refit_months']:>7} {r['mae_kwh']:>8.3f} "
                  f"{r['median_mape_pct']:>8.1f}% {r['within_30_pct']:>6.1f}% "
                  f"{str(r['plegma_w30_pct']):>11}%  {verdict}")

        print(f"\n  Interpretation:")
        print(f"  W30% >= 60% on REFIT → model generalizes well → keep separate models")
        print(f"  W30% <  50% on REFIT → model doesn't generalize → combine datasets")
        print(f"\n  All outputs in: {OUTPUT_DIR.resolve()}")

    print(f"\n{'='*70}\n  TEST COMPLETE\n{'='*70}\n")


if __name__ == "__main__":
    run_generalization_test()
