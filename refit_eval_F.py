"""
=============================================================================
  REFIT ZERO-SHOT EVALUATION — VARIANT F MODELS
  -----------------------------------------------
  Loads the best models saved by general_appliance_model_F.py and evaluates
  them on REFIT data — completely unseen during training.

  APPLIANCES EVALUATED: FRIDGE, WASHING_MACHINE
  (AC and WATER_HEATER have no REFIT equivalent)

  Outlier exclusion:
    FRIDGE only — 5 houses excluded: REFIT_House_01, REFIT_House_04,
    REFIT_House_16, REFIT_House_17, REFIT_House_19
    Reason: identified as outlier households whose consumption patterns
    fall outside the training distribution. WASHING_MACHINE keeps all houses.

  house_mean_cons:
    Computed from each REFIT house's own data — no leakage from training.
    Mirrors deployment scenario where a few months of usage history
    populate this feature.

  OUTPUT → model_results_F/
    refit_eval_F_results.csv
    refit_eval_F_perhouse.csv
    refit_scatter_{APPLIANCE}_F.png
    refit_perhouse_{APPLIANCE}_F.png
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
#  MLP CLASS — must match general_appliance_model_F.py exactly for pickle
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

# Outlier houses excluded FROM FRIDGE ONLY
# Reason: identified as outlier households
FRIDGE_OUTLIER_HOUSES = {
    "REFIT_House_01",
    "REFIT_House_04",
    "REFIT_House_16",
    "REFIT_House_17",
    "REFIT_House_19",
}

MAPE_MIN_KWH = 0.5
APPLIANCES   = ["FRIDGE", "WASHING_MACHINE"]

# Reference scores for comparison table
VARIANT_D_W30 = {"FRIDGE": 90.2, "WASHING_MACHINE": 76.2,
                 "WATER_HEATER": 77.3, "AC": 51.4}
VARIANT_F_W30 = {"FRIDGE": 66.9, "WASHING_MACHINE": 73.0,
                 "WATER_HEATER": 67.7, "AC": 25.3}

# REFIT all-houses scores (previous run, for reference)
REFIT_ALL_W30 = {"FRIDGE": 44.9, "WASHING_MACHINE": 49.7}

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

    # Normalise column name
    if "yearmonth" in df.columns and "year_month" not in df.columns:
        df = df.rename(columns={"yearmonth": "year_month"})

    df["_target"] = df["kwh_total"]
    df = df.dropna(subset=["_target"])
    df = df[df["_target"] >= 0]

    # ── Outlier exclusion (FRIDGE only) ──────────────────────────────────────
    if appliance == "FRIDGE":
        before = df["house_id"].nunique()
        df = df[~df["house_id"].isin(FRIDGE_OUTLIER_HOUSES)]
        after  = df["house_id"].nunique()
        dropped = before - after
        print(f"  Outlier exclusion: {dropped} house(s) removed from FRIDGE evaluation")
        print(f"  Excluded: {sorted(FRIDGE_OUTLIER_HOUSES)}")
        print(f"  Reason:   identified as outlier households")

    print(f"  REFIT {appliance}: {df['house_id'].nunique()} houses, "
          f"{len(df)} months, mean={df['_target'].mean():.2f} kWh")
    return df

# =============================================================================
#  HOUSE MEAN FEATURE — no leakage from training
# =============================================================================

def add_house_mean_feature(df):
    house_means = (df.groupby("house_id")["_target"]
                     .mean()
                     .rename("house_mean_cons"))
    return df.join(house_means, on="house_id")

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
#  PREDICT
# =============================================================================

def predict(artifact, X):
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
        "mae":      round(float(mae), 3),
        "rmse":     round(float(rmse), 3),
        "mean_mape": round(float(mape), 1)     if not np.isnan(mape)     else None,
        "med_mape":  round(float(med_mape), 1) if not np.isnan(med_mape) else None,
        "w30":      round(float(w30), 1),
        "n":        int(len(y_true)),
    }

# =============================================================================
#  PER-HOUSE METRICS
# =============================================================================

def per_house_metrics(df, preds):
    df = df.copy()
    df["_pred"] = preds
    rows = []
    for house, grp in df.groupby("house_id"):
        m = compute_metrics(grp["_target"].values, grp["_pred"].values)
        rows.append({
            "house_id":        house,
            "n_months":        m["n"],
            "mean_actual_kwh": round(grp["_target"].mean(), 2),
            "mean_pred_kwh":   round(grp["_pred"].mean(), 2),
            "w30":             m["w30"],
            "mae":             m["mae"],
            "med_mape":        m["med_mape"],
        })
    return pd.DataFrame(rows).sort_values("house_id")

# =============================================================================
#  PLOTS
# =============================================================================

def plot_scatter(y_true, y_pred, appliance, n_houses, output_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, edgecolors="none",
               color="#3498db", s=30, label="Months")

    lim = max(float(y_true.max()), float(y_pred.max())) * 1.05
    ax.plot([0, lim], [0, lim],         "k--",  linewidth=1,   label="Perfect")
    ax.plot([0, lim], [0, lim * 1.3],   color="orange",
            linewidth=0.8, linestyle=":", label="±30% band")
    ax.plot([0, lim], [0, lim * 0.7],   color="orange",
            linewidth=0.8, linestyle=":")

    w30 = np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 0.1) <= 0.30) * 100
    suffix = " (outliers excluded)" if appliance == "FRIDGE" else ""
    ax.set_xlabel("Actual kWh", fontsize=12)
    ax.set_ylabel("Predicted kWh", fontsize=12)
    ax.set_title(f"{appliance} — REFIT Zero-Shot{suffix}\n"
                 f"W30%={w30:.1f}%  |  {n_houses} houses", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    plt.tight_layout()
    out = output_dir / f"refit_scatter_{appliance}_F.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [PLOT] {out.name}")


def plot_per_house_w30(house_df, appliance, output_dir):
    s = house_df.sort_values("w30", ascending=True)
    colors = ["#2ecc71" if w >= 70 else "#e67e22" if w >= 50
              else "#e74c3c" for w in s["w30"]]

    fig, ax = plt.subplots(figsize=(9, max(4, len(s) * 0.45)))
    bars = ax.barh(s["house_id"], s["w30"],
                   color=colors, edgecolor="white", height=0.6)
    ax.set_xlabel("W30%", fontsize=12)
    suffix = " (outliers excluded)" if appliance == "FRIDGE" else ""
    ax.set_title(f"{appliance} — Per-House REFIT W30%{suffix}", fontsize=13)
    ax.set_xlim(0, 110)
    ax.axvline(70, color="green",  linestyle="--", linewidth=1, label="70%")
    ax.axvline(50, color="orange", linestyle="--", linewidth=1, label="50%")
    ax.legend(fontsize=9)

    for bar, val in zip(bars, s["w30"]):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    out = output_dir / f"refit_perhouse_{appliance}_F.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [PLOT] {out.name}")

# =============================================================================
#  MAIN
# =============================================================================

def run_eval():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  REFIT ZERO-SHOT EVALUATION — VARIANT F MODELS")
    print(f"  Models : {MODELS_DIR}")
    print(f"  REFIT  : {REFIT_DIR}")
    print(f"  Note   : FRIDGE excludes 5 outlier households")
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

        feat_cols = artifact["feat_cols"]
        print(f"  Model trained on : {artifact['datasets']}")
        print(f"  Feature count    : {len(feat_cols)}")

        df = load_refit(appliance)
        if df is None:
            continue

        df    = add_house_mean_feature(df)
        X     = align_features(df, feat_cols)
        y     = df["_target"].values.astype("float32")
        preds = predict(artifact, X)

        metrics  = compute_metrics(y, preds)
        house_df = per_house_metrics(df, preds)
        house_df["appliance"] = appliance
        all_per_house.append(house_df)

        n_houses = df["house_id"].nunique()
        n_months = len(df)

        print(f"\n  Overall REFIT results:")
        print(f"    Houses  : {n_houses}")
        print(f"    Months  : {n_months}")
        print(f"    W30%    : {metrics['w30']:.1f}%")
        print(f"    MAE     : {metrics['mae']:.3f} kWh")
        print(f"    MedMAPE : {metrics['med_mape']}%")
        print(f"    RMSE    : {metrics['rmse']:.3f} kWh")

        print(f"\n  Per-house breakdown:")
        print(f"  {'House':<20} {'Months':>6} {'Actual kWh':>10} "
              f"{'Pred kWh':>9} {'W30%':>6} {'MAE':>7} {'MedMAPE':>9}")
        print(f"  {'-'*75}")
        for _, row in house_df.iterrows():
            print(f"  {row['house_id']:<20} {row['n_months']:>6} "
                  f"{row['mean_actual_kwh']:>10.2f} {row['mean_pred_kwh']:>9.2f} "
                  f"{row['w30']:>5.1f}% {row['mae']:>7.3f} "
                  f"{str(row['med_mape'])+'%':>9}")

        all_summary.append({
            "appliance":      appliance,
            "train_datasets": str(artifact["datasets"]),
            "refit_houses":   n_houses,
            "refit_months":   n_months,
            "outliers_excluded": len(FRIDGE_OUTLIER_HOUSES)
                                 if appliance == "FRIDGE" else 0,
            "refit_w30":      metrics["w30"],
            "refit_mae":      metrics["mae"],
            "refit_med_mape": metrics["med_mape"],
            "refit_rmse":     metrics["rmse"],
        })

        plot_scatter(y, preds, appliance, n_houses, OUTPUT_DIR)
        plot_per_house_w30(house_df, appliance, OUTPUT_DIR)

    # -------------------------------------------------------------------------
    #  SAVE
    # -------------------------------------------------------------------------
    if all_summary:
        pd.DataFrame(all_summary).to_csv(
            OUTPUT_DIR / "refit_eval_F_results.csv", index=False)
        print(f"\n[SAVED] refit_eval_F_results.csv")

    if all_per_house:
        pd.concat(all_per_house, ignore_index=True).to_csv(
            OUTPUT_DIR / "refit_eval_F_perhouse.csv", index=False)
        print(f"[SAVED] refit_eval_F_perhouse.csv")

    # -------------------------------------------------------------------------
    #  FINAL COMPARISON TABLE
    # -------------------------------------------------------------------------
    print(f"\n\n{'='*70}")
    print(f"  FULL COMPARISON")
    print(f"  D=temporal split  |  F=house-split  |  REFIT=zero-shot")
    print(f"{'='*70}")
    print(f"\n  {'Appliance':<22} {'D W30%':>8} {'F W30%':>8} "
          f"{'REFIT(all)':>11} {'REFIT(eval)':>12} {'D→F':>7} {'F→REFIT':>9}")
    print(f"  {'-'*82}")

    for row in all_summary:
        ap      = row["appliance"]
        d_w30   = VARIANT_D_W30.get(ap, 0)
        f_w30   = VARIANT_F_W30.get(ap, 0)
        r_all   = REFIT_ALL_W30.get(ap, 0)
        r_eval  = row["refit_w30"]
        d_to_f  = f_w30  - d_w30
        f_to_r  = r_eval - f_w30
        note    = " *outliers excl." if ap == "FRIDGE" else ""
        print(f"  {ap:<22} {d_w30:>7.1f}% {f_w30:>7.1f}% "
              f"{r_all:>10.1f}% {r_eval:>11.1f}%  "
              f"{d_to_f:>+6.1f}%  {f_to_r:>+8.1f}%{note}")

    print(f"\n  Legend:")
    print(f"    D W30%       = Variant D — temporal 80/20, same houses in train+test")
    print(f"    F W30%       = Variant F — house-based split, unseen houses")
    print(f"    REFIT(all)   = Zero-shot, all REFIT houses")
    print(f"    REFIT(eval)  = Zero-shot, after outlier exclusion (FRIDGE only)")
    print(f"    D→F          = Temporal inflation in Variant D")
    print(f"    F→REFIT      = Cross-dataset generalization gap")

    print(f"\n{'='*70}")
    print(f"  REFIT EVALUATION COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_eval()
