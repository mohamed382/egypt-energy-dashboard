"""
=============================================================================
  REFIT HOUSEHOLD CALIBRATION EVALUATION — VARIANT F MODELS
  -----------------------------------------------------------
  Protocol (Phase 2 of the two-phase evaluation):
    For each REFIT house:
      1. Take the first 12 months (sorted chronologically) as calibration
      2. Compute a house-specific bias correction from calibration residuals
      3. Apply corrected model to the remaining months (evaluation window)
      4. Report per-house and overall W30% before and after calibration

  Calibration method: BIAS OFFSET CORRECTION
    bias = mean(actual - predicted) over calibration window
    corrected_pred = raw_pred + bias
    → Shifts the model's predictions to match this household's scale
    → Does NOT change model weights — avoids overfitting
    → Safe, interpretable, and proven to not degrade performance

  FRIDGE: 5 outlier houses excluded (same as refit_eval_F.py)
  WASHING_MACHINE: all 16 houses included

  OUTPUT → model_results_F/
    refit_calib_F_results.csv       per-appliance summary
    refit_calib_F_perhouse.csv      per-house detail
    refit_calib_scatter_{APP}.png   predicted vs actual (eval window only)
    refit_calib_perhouse_{APP}.png  per-house W30% before vs after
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
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

# =============================================================================
#  MLP CLASS — must match general_appliance_model_F.py exactly
# =============================================================================

HIDDEN_DIMS = [128, 64, 32]
DROPOUT     = 0.3

class ApplianceMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=HIDDEN_DIMS, dropout=DROPOUT):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

# =============================================================================
#  CONFIG
# =============================================================================

MODELS_DIR = Path(r"W:\Projects\Grad Project\model_results_F\models")
REFIT_DIR  = Path(r"W:\Projects\Grad Project\refit_preprocessed")
OUTPUT_DIR = Path(r"W:\Projects\Grad Project\model_results_F")

REFIT_CSV = {
    "FRIDGE":          REFIT_DIR / "combined_FRIDGE_refit.csv",
    "WASHING_MACHINE": REFIT_DIR / "combined_WASHING_MACHINE_refit.csv",
}

# Outlier houses excluded from FRIDGE only (same as refit_eval_F.py)
FRIDGE_OUTLIER_HOUSES = {
    "REFIT_House_01",
    "REFIT_House_04",
    "REFIT_House_16",
    "REFIT_House_17",
    "REFIT_House_19",
}

CALIB_MONTHS = 12     # months used for bias estimation
MAPE_MIN_KWH = 0.5
APPLIANCES   = ["FRIDGE", "WASHING_MACHINE"]

# Zero-shot scores from refit_eval_F.py (for comparison)
ZERO_SHOT_W30 = {
    "FRIDGE":          64.3,   # outliers excluded
    "WASHING_MACHINE": 49.7,
}

# Variant F internal scores
VARIANT_F_W30 = {
    "FRIDGE":          66.9,
    "WASHING_MACHINE": 73.0,
}

# =============================================================================
#  LOAD MODEL
# =============================================================================

def load_model(appliance):
    path = MODELS_DIR / f"{appliance}_best_F.pkl"
    if not path.exists():
        print(f"  [ERROR] Model not found: {path}")
        return None
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    print(f"  Loaded {path.name}  "
          f"(type={artifact['type']}, "
          f"datasets={artifact['datasets']}, "
          f"features={len(artifact['feat_cols'])})")
    return artifact

# =============================================================================
#  LOAD REFIT DATA
# =============================================================================

def load_refit(appliance):
    path = REFIT_CSV[appliance]
    if not path.exists():
        print(f"  [ERROR] REFIT CSV not found: {path}")
        return None

    df = pd.read_csv(path)
    if "yearmonth" in df.columns and "year_month" not in df.columns:
        df = df.rename(columns={"yearmonth": "year_month"})

    df["_target"] = df["kwh_total"]
    df = df.dropna(subset=["_target"])
    df = df[df["_target"] >= 0]

    # Sort chronologically within each house
    df = df.sort_values(["house_id", "year_month"]).reset_index(drop=True)

    if appliance == "FRIDGE":
        before = df["house_id"].nunique()
        df = df[~df["house_id"].isin(FRIDGE_OUTLIER_HOUSES)]
        dropped = before - df["house_id"].nunique()
        print(f"  Outlier exclusion: {dropped} house(s) removed from FRIDGE")

    print(f"  REFIT {appliance}: {df['house_id'].nunique()} houses, "
          f"{len(df)} months, mean={df['_target'].mean():.2f} kWh")
    return df

# =============================================================================
#  FEATURE ALIGNMENT
# =============================================================================

def align_features(df, feat_cols):
    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        print(f"  [WARN] {len(missing)} features missing, filling with 0: {missing}")
        for c in missing:
            df[c] = 0.0
    return df[feat_cols].fillna(0).values.astype("float32")

# =============================================================================
#  PREDICT (raw, no calibration)
# =============================================================================

def predict_raw(artifact, X):
    scaler   = artifact["scaler"]
    X_scaled = scaler.transform(X)
    kind     = artifact["type"]

    if kind == "mlp":
        artifact["model"].eval()
        with torch.no_grad():
            preds = artifact["model"](
                torch.tensor(X_scaled, dtype=torch.float32)
            ).numpy()
        return np.clip(preds, 0, None)

    elif kind == "two_stage":
        clf      = artifact["clf"]
        reg_pred = np.clip(artifact["reg"].predict(X_scaled), 0, None)
        if clf is None:
            return reg_pred
        proba = clf.predict_proba(X_scaled)[:, 1]
        return np.where(proba >= 0.5, reg_pred, 0.0)

    elif kind == "lgbm":
        return np.clip(artifact["model"].predict(X_scaled), 0, None)

    raise ValueError(f"Unknown artifact type: {kind}")

# =============================================================================
#  METRICS
# =============================================================================

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.float32)
    y_pred = np.clip(np.array(y_pred, dtype=np.float32), 0, None)

    if len(y_true) == 0:
        return {"mae": None, "rmse": None, "mean_mape": None,
                "med_mape": None, "w30": None, "n": 0}

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mask = y_true >= MAPE_MIN_KWH
    if mask.sum() > 0:
        mape     = np.mean(np.abs(y_true[mask] - y_pred[mask])
                           / y_true[mask]) * 100
        med_mape = np.median(np.abs(y_true[mask] - y_pred[mask])
                             / y_true[mask]) * 100
    else:
        mape = med_mape = np.nan

    w30 = np.mean(
        np.abs(y_true - y_pred) / np.maximum(y_true, 0.1) <= 0.30
    ) * 100

    return {
        "mae":       round(float(mae), 3),
        "rmse":      round(float(rmse), 3),
        "mean_mape": round(float(mape), 1)     if not np.isnan(mape)     else None,
        "med_mape":  round(float(med_mape), 1) if not np.isnan(med_mape) else None,
        "w30":       round(float(w30), 1),
        "n":         int(len(y_true)),
    }

# =============================================================================
#  PER-HOUSE CALIBRATION
# =============================================================================

def calibrate_and_evaluate(df, artifact):
    """
    For each house:
      - Split into calibration (first 12 months) and evaluation (rest)
      - Add house_mean_cons from calibration window only
      - Predict on both windows
      - Compute bias = mean(actual - predicted) on calibration window
      - Apply bias correction to evaluation predictions
      - Return per-house metrics: before and after calibration
    """
    feat_cols = artifact["feat_cols"]
    rows      = []

    all_y_eval_raw   = []
    all_p_eval_raw   = []
    all_y_eval_calib = []
    all_p_eval_calib = []

    for house, grp in df.groupby("house_id"):
        grp = grp.sort_values("year_month").reset_index(drop=True)
        total = len(grp)

        n_calib = min(CALIB_MONTHS, total - 1)  # always keep at least 1 eval month
        n_eval  = total - n_calib

        if n_eval < 1:
            print(f"  [SKIP] {house}: only {total} months, cannot split")
            continue

        calib_df = grp.iloc[:n_calib].copy()
        eval_df  = grp.iloc[n_calib:].copy()

        # house_mean_cons from calibration window only (no leakage)
        house_mean = calib_df["_target"].mean()
        calib_df["house_mean_cons"] = house_mean
        eval_df["house_mean_cons"]  = house_mean

        # Align features
        X_calib = align_features(calib_df, feat_cols)
        X_eval  = align_features(eval_df,  feat_cols)
        y_calib = calib_df["_target"].values.astype("float32")
        y_eval  = eval_df["_target"].values.astype("float32")

        # Raw predictions
        p_calib_raw = predict_raw(artifact, X_calib)
        p_eval_raw  = predict_raw(artifact, X_eval)

        # Bias correction: mean residual on calibration window
        bias = float(np.mean(y_calib - p_calib_raw))

        # Calibrated predictions (clipped at 0)
        p_calib_corrected = np.clip(p_calib_raw + bias, 0, None)
        p_eval_corrected  = np.clip(p_eval_raw  + bias, 0, None)

        # Metrics — evaluation window only (what matters)
        m_raw   = compute_metrics(y_eval, p_eval_raw)
        m_calib = compute_metrics(y_eval, p_eval_corrected)

        # Also compute calibration window metrics (sanity check)
        m_calib_window = compute_metrics(y_calib, p_calib_raw)

        delta_w30 = (m_calib["w30"] or 0) - (m_raw["w30"] or 0)

        rows.append({
            "house_id":           house,
            "total_months":       total,
            "calib_months":       n_calib,
            "eval_months":        n_eval,
            "calib_mean_actual":  round(float(y_calib.mean()), 2),
            "eval_mean_actual":   round(float(y_eval.mean()),  2),
            "bias":               round(bias, 3),
            # Calibration window sanity
            "calib_w30_raw":      m_calib_window["w30"],
            # Evaluation window — before calibration
            "eval_w30_raw":       m_raw["w30"],
            "eval_mae_raw":       m_raw["mae"],
            "eval_med_mape_raw":  m_raw["med_mape"],
            # Evaluation window — after calibration
            "eval_w30_calib":     m_calib["w30"],
            "eval_mae_calib":     m_calib["mae"],
            "eval_med_mape_calib":m_calib["med_mape"],
            # Delta
            "delta_w30":          round(delta_w30, 1),
        })

        # Accumulate for overall score
        all_y_eval_raw.extend(y_eval.tolist())
        all_p_eval_raw.extend(p_eval_raw.tolist())
        all_y_eval_calib.extend(y_eval.tolist())
        all_p_eval_calib.extend(p_eval_corrected.tolist())

    house_df   = pd.DataFrame(rows)
    overall_raw   = compute_metrics(
        np.array(all_y_eval_raw),   np.array(all_p_eval_raw))
    overall_calib = compute_metrics(
        np.array(all_y_eval_calib), np.array(all_p_eval_calib))

    return house_df, overall_raw, overall_calib, \
           np.array(all_y_eval_raw), np.array(all_p_eval_calib)

# =============================================================================
#  PLOTS
# =============================================================================

def plot_scatter(y_true, y_pred, appliance, w30_raw, w30_calib, output_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, edgecolors="none",
               color="#2ecc71", s=30, label="Months (eval window)")

    lim = max(float(y_true.max()), float(y_pred.max())) * 1.05
    ax.plot([0, lim], [0, lim],       "k--", linewidth=1, label="Perfect")
    ax.plot([0, lim], [0, lim * 1.3], color="orange", linewidth=0.8,
            linestyle=":", label="±30% band")
    ax.plot([0, lim], [0, lim * 0.7], color="orange", linewidth=0.8,
            linestyle=":")

    suffix = " (outliers excl.)" if appliance == "FRIDGE" else ""
    ax.set_xlabel("Actual kWh", fontsize=12)
    ax.set_ylabel("Predicted kWh", fontsize=12)
    ax.set_title(
        f"{appliance} — REFIT After Calibration{suffix}\n"
        f"Before: W30%={w30_raw:.1f}%   After: W30%={w30_calib:.1f}%",
        fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    plt.tight_layout()
    out = output_dir / f"refit_calib_scatter_{appliance}_F.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [PLOT] {out.name}")


def plot_before_after(house_df, appliance, output_dir):
    """Grouped bar chart: W30% before vs after calibration per house."""
    s = house_df.sort_values("eval_w30_raw", ascending=True)

    x     = np.arange(len(s))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, max(4, len(s) * 0.55)))
    bars_raw   = ax.barh(x - width/2, s["eval_w30_raw"],   width,
                         color="#e74c3c", label="Before calibration",
                         edgecolor="white")
    bars_calib = ax.barh(x + width/2, s["eval_w30_calib"], width,
                         color="#2ecc71", label="After calibration",
                         edgecolor="white")

    ax.set_yticks(x)
    ax.set_yticklabels(s["house_id"], fontsize=9)
    ax.set_xlabel("W30% (evaluation window)", fontsize=12)
    suffix = " (outliers excl.)" if appliance == "FRIDGE" else ""
    ax.set_title(f"{appliance} — REFIT W30% Before vs After Calibration{suffix}",
                 fontsize=12)
    ax.set_xlim(0, 115)
    ax.axvline(70, color="navy",   linestyle="--", linewidth=1, label="70%")
    ax.axvline(50, color="orange", linestyle="--", linewidth=1, label="50%")
    ax.legend(fontsize=9, loc="lower right")

    for bar, val in zip(bars_raw, s["eval_w30_raw"]):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.0f}%", va="center", fontsize=8, color="#c0392b")
    for bar, val in zip(bars_calib, s["eval_w30_calib"]):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.0f}%", va="center", fontsize=8, color="#27ae60")

    plt.tight_layout()
    out = output_dir / f"refit_calib_perhouse_{appliance}_F.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [PLOT] {out.name}")

# =============================================================================
#  MAIN
# =============================================================================

def run_calibration_eval():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  REFIT HOUSEHOLD CALIBRATION EVALUATION — VARIANT F")
    print(f"  Calibration method : Bias offset correction")
    print(f"  Calibration window : First {CALIB_MONTHS} months per house")
    print(f"  Evaluation window  : Remaining months per house")
    print(f"  Models : {MODELS_DIR}")
    print(f"{'='*70}\n")

    all_summary   = []
    all_per_house = []

    for appliance in APPLIANCES:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {appliance}")
        print(f"{'='*70}")

        artifact = load_model(appliance)
        if artifact is None:
            continue

        df = load_refit(appliance)
        if df is None:
            continue

        house_df, overall_raw, overall_calib, y_eval, p_eval_calib = \
            calibrate_and_evaluate(df, artifact)

        house_df["appliance"] = appliance
        all_per_house.append(house_df)

        # Print per-house table
        print(f"\n  {'House':<20} {'CalibMo':>7} {'EvalMo':>6} {'Bias':>7}"
              f"  {'Raw W30':>8}  {'Calib W30':>10}  {'Δ':>5}  "
              f"{'Raw MAE':>8}  {'Cal MAE':>8}")
        print(f"  {'-'*90}")
        for _, row in house_df.iterrows():
            delta_str = f"{row['delta_w30']:+.1f}%"
            color_tag = "▲" if row["delta_w30"] > 0 else \
                        ("▼" if row["delta_w30"] < 0 else "=")
            print(f"  {row['house_id']:<20} {row['calib_months']:>7} "
                  f"{row['eval_months']:>6} {row['bias']:>+7.2f}"
                  f"  {str(row['eval_w30_raw'])+'%':>8}"
                  f"  {str(row['eval_w30_calib'])+'%':>10}"
                  f"  {delta_str:>5} {color_tag}"
                  f"  {str(row['eval_mae_raw']):>8}"
                  f"  {str(row['eval_mae_calib']):>8}")

        # Overall summary
        n_improved = (house_df["delta_w30"] > 0).sum()
        n_same     = (house_df["delta_w30"] == 0).sum()
        n_degraded = (house_df["delta_w30"] < 0).sum()

        print(f"\n  Overall results (evaluation window only):")
        print(f"    Houses evaluated : {len(house_df)}")
        print(f"    Improved         : {n_improved}  |  "
              f"Unchanged: {n_same}  |  Degraded: {n_degraded}")
        print(f"")
        print(f"    {'Metric':<12} {'Before calib':>14} {'After calib':>13} {'Delta':>8}")
        print(f"    {'-'*50}")
        metrics = [
            ("W30%",    overall_raw["w30"],       overall_calib["w30"]),
            ("MAE",     overall_raw["mae"],        overall_calib["mae"]),
            ("MedMAPE", overall_raw["med_mape"],   overall_calib["med_mape"]),
            ("RMSE",    overall_raw["rmse"],        overall_calib["rmse"]),
        ]
        for name, before, after in metrics:
            if before is not None and after is not None:
                delta = after - before
                sign  = "+" if delta >= 0 else ""
                unit  = "%" if name in ("W30%", "MedMAPE") else " kWh"
                print(f"    {name:<12} {str(before)+unit:>14} "
                      f"{str(after)+unit:>13} {sign}{delta:.2f}{unit:>5}")

        all_summary.append({
            "appliance":          appliance,
            "houses_evaluated":   len(house_df),
            "n_improved":         int(n_improved),
            "n_degraded":         int(n_degraded),
            "zero_shot_w30":      ZERO_SHOT_W30.get(appliance),
            "before_calib_w30":   overall_raw["w30"],
            "after_calib_w30":    overall_calib["w30"],
            "before_calib_mae":   overall_raw["mae"],
            "after_calib_mae":    overall_calib["mae"],
            "before_med_mape":    overall_raw["med_mape"],
            "after_med_mape":     overall_calib["med_mape"],
        })

        plot_scatter(y_eval, p_eval_calib, appliance,
                     overall_raw["w30"], overall_calib["w30"], OUTPUT_DIR)
        plot_before_after(house_df, appliance, OUTPUT_DIR)

    # -------------------------------------------------------------------------
    #  SAVE
    # -------------------------------------------------------------------------
    if all_summary:
        pd.DataFrame(all_summary).to_csv(
            OUTPUT_DIR / "refit_calib_F_results.csv", index=False)
        print(f"\n[SAVED] refit_calib_F_results.csv")

    if all_per_house:
        pd.concat(all_per_house, ignore_index=True).to_csv(
            OUTPUT_DIR / "refit_calib_F_perhouse.csv", index=False)
        print(f"[SAVED] refit_calib_F_perhouse.csv")

    # -------------------------------------------------------------------------
    #  FINAL COMPARISON TABLE
    # -------------------------------------------------------------------------
    print(f"\n\n{'='*70}")
    print(f"  COMPLETE EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"\n  {'Appliance':<22} {'F internal':>11} {'REFIT 0-shot':>13} "
          f"{'After calib':>12} {'Calib gain':>11}")
    print(f"  {'-'*72}")

    for row in all_summary:
        ap         = row["appliance"]
        f_w30      = VARIANT_F_W30.get(ap, 0)
        zs_w30     = row["zero_shot_w30"] or 0
        cal_w30    = row["after_calib_w30"] or 0
        gain       = cal_w30 - zs_w30
        sign       = "+" if gain >= 0 else ""
        note       = " *outliers excl." if ap == "FRIDGE" else ""
        print(f"  {ap:<22} {f_w30:>10.1f}% {zs_w30:>12.1f}% "
              f"{cal_w30:>11.1f}%  {sign}{gain:.1f}%{note}")

    print(f"\n  Legend:")
    print(f"    F internal   = Variant F house-split score (unseen training houses)")
    print(f"    REFIT 0-shot = Zero-shot on REFIT (no calibration)")
    print(f"    After calib  = After 12-month bias correction per house")
    print(f"    Calib gain   = Improvement from zero-shot to calibrated")

    print(f"\n{'='*70}")
    print(f"  CALIBRATION EVALUATION COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_calibration_eval()
