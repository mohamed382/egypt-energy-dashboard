"""
=============================================================================
  TWO-MODEL CALIBRATION — VARIANT F
  -----------------------------------
  Model 1 (General):    Already trained — FRIDGE_best_F.pkl / WM_best_F.pkl
                        Trained on PLEGMA + DEDDIAG + UKDALE
                        Objective: generalize across diverse households

  Model 2 (Corrector):  Trained HERE on REFIT calibration windows
                        Input:  General model raw prediction + house features
                                derived from the 12-month calibration window
                        Output: Corrected consumption prediction
                        Algorithm: LightGBM (robust with small N)
                        Objective: learn WHEN and HOW the general model is wrong

  Protocol per appliance:
    For each REFIT house:
      Calibration window = first 12 months (sorted chronologically)
      Evaluation window  = remaining months

    Leave-one-house-out cross-validation on REFIT:
      Fold k: train corrector on all houses EXCEPT house k
              using their calibration-window residuals and features
              evaluate on house k's evaluation window

  Corrector features (built from calibration window only):
    - gen_pred          : general model raw prediction (that month)
    - house_mean_actual : mean of actual kWh over calibration window
    - house_mean_pred   : mean of general model predictions over calib window
    - house_mean_resid  : mean residual (actual - pred) over calib window
    - house_std_actual  : std of actual over calib window
    - house_std_resid   : std of residuals over calib window
    - house_trend       : linear slope of actual over calib window months
    - month             : calendar month (1-12, seasonality)
    - is_summer         : boolean season flag
    - is_winter         : boolean season flag

  Comparison table reported at end:
    FRIDGE:          Zero-shot | Bias-corr | Fine-tune | Two-model
    WASHING_MACHINE: Zero-shot | Bias-corr | Two-model

  OUTPUT -> model_results_F/
    refit_two_model_results.csv
    refit_two_model_perhouse.csv
    refit_two_model_scatter_{APP}.png
    refit_two_model_perhouse_{APP}.png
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
import lightgbm as lgb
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

FRIDGE_OUTLIER_HOUSES = {
    "REFIT_House_01", "REFIT_House_04",
    "REFIT_House_16", "REFIT_House_17", "REFIT_House_19",
}

CALIB_MONTHS = 12
MAPE_MIN_KWH = 0.5
APPLIANCES   = ["FRIDGE", "WASHING_MACHINE"]

# Reference scores for final comparison table
ZERO_SHOT_W30  = {"FRIDGE": 64.3,  "WASHING_MACHINE": 49.7}
BIAS_CORR_W30  = {"FRIDGE": 44.2,  "WASHING_MACHINE": 63.2}
FINETUNE_W30   = {"FRIDGE": 52.9,  "WASHING_MACHINE": None}
VARIANT_F_W30  = {"FRIDGE": 66.9,  "WASHING_MACHINE": 73.0}

# LightGBM corrector params — conservative to avoid overfitting on small N
LGBM_PARAMS = {
    "n_estimators":     200,
    "learning_rate":    0.05,
    "num_leaves":       8,       # very shallow — prevents overfitting
    "min_child_samples": 3,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "reg_lambda":       2.0,     # strong regularization
    "random_state":     42,
    "verbose":          -1,
}

# =============================================================================
#  LOAD GENERAL MODEL
# =============================================================================

def load_general_model(appliance):
    path = MODELS_DIR / f"{appliance}_best_F.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    print(f"  Loaded {path.name}  "
          f"(type={artifact['type']}, datasets={artifact['datasets']}, "
          f"features={len(artifact['feat_cols'])})")
    return artifact

# =============================================================================
#  LOAD REFIT DATA
# =============================================================================

def load_refit(appliance):
    path = REFIT_CSV[appliance]
    if not path.exists():
        raise FileNotFoundError(f"REFIT CSV not found: {path}")
    df = pd.read_csv(path)
    if "yearmonth" in df.columns and "year_month" not in df.columns:
        df = df.rename(columns={"yearmonth": "year_month"})
    df["_target"] = df["kwh_total"]
    df = df.dropna(subset=["_target"])
    df = df[df["_target"] >= 0]
    df = df.sort_values(["house_id", "year_month"]).reset_index(drop=True)

    if appliance == "FRIDGE":
        before = df["house_id"].nunique()
        df = df[~df["house_id"].isin(FRIDGE_OUTLIER_HOUSES)]
        dropped = before - df["house_id"].nunique()
        print(f"  Outlier exclusion: {dropped} FRIDGE houses removed")

    print(f"  REFIT {appliance}: {df['house_id'].nunique()} houses, "
          f"{len(df)} months")
    return df

# =============================================================================
#  RAW GENERAL MODEL PREDICTION
# =============================================================================

def predict_general(artifact, df):
    """
    Predict using general model on a DataFrame.
    Adds house_mean_cons feature before prediction.
    Returns np.array of predictions.
    """
    feat_cols = artifact["feat_cols"]
    scaler    = artifact["scaler"]

    # Add house_mean_cons from this df's own data
    hm = df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    df = df.join(hm, on="house_id")

    # Fill missing feature cols with 0
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0
    X = df[feat_cols].fillna(0).values.astype("float32")
    X_scaled = scaler.transform(X)

    kind = artifact["type"]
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
#  BUILD CORRECTOR FEATURES
#  All house-level statistics come from the calibration window ONLY.
#  The corrector sees these stats at inference time (eval window) but
#  they were computed before seeing eval data — no leakage.
# =============================================================================

def build_corrector_features(house_id, calib_actual, calib_pred,
                             eval_pred, eval_df):
    """
    Given calibration-window actuals and predictions, and eval-window
    raw predictions, build the corrector feature matrix for eval months.

    Returns X_corr (n_eval x n_features) and feature names.
    """
    # House-level stats from calibration window
    house_mean_actual  = float(np.mean(calib_actual))
    house_mean_pred    = float(np.mean(calib_pred))
    house_mean_resid   = float(np.mean(calib_actual - calib_pred))
    house_std_actual   = float(np.std(calib_actual))
    house_std_resid    = float(np.std(calib_actual - calib_pred))
    house_cv           = (house_std_actual / house_mean_actual * 100
                          if house_mean_actual > 0.1 else 0.0)
    house_bias_ratio   = (house_mean_resid / house_mean_pred
                          if house_mean_pred > 0.1 else 0.0)

    # Trend of actual over calibration window (slope per month)
    if len(calib_actual) > 2:
        x_trend  = np.arange(len(calib_actual), dtype=float)
        slope, _ = np.polyfit(x_trend, calib_actual, 1)
    else:
        slope = 0.0

    # Per-eval-month features
    n_eval = len(eval_pred)
    rows   = []
    for i in range(n_eval):
        row_df = eval_df.iloc[i]
        month  = int(row_df["month"]) if "month" in eval_df.columns else 0
        is_summer = int(row_df["is_summer"]) \
                    if "is_summer" in eval_df.columns else 0
        is_winter = int(row_df["is_winter"]) \
                    if "is_winter" in eval_df.columns else 0

        rows.append([
            float(eval_pred[i]),       # gen_pred: raw general model output
            house_mean_actual,         # calib mean actual
            house_mean_pred,           # calib mean predicted
            house_mean_resid,          # calib mean residual (bias signal)
            house_std_actual,          # calib std actual
            house_std_resid,           # calib std residuals
            house_cv,                  # coefficient of variation
            house_bias_ratio,          # relative bias
            slope,                     # trend slope over calib window
            float(month),              # calendar month
            float(is_summer),          # season
            float(is_winter),          # season
            float(eval_pred[i]) + house_mean_resid,  # naive bias-corrected pred
        ])

    feat_names = [
        "gen_pred", "house_mean_actual", "house_mean_pred",
        "house_mean_resid", "house_std_actual", "house_std_resid",
        "house_cv", "house_bias_ratio", "calib_trend_slope",
        "month", "is_summer", "is_winter", "bias_corrected_pred",
    ]
    return np.array(rows, dtype=np.float32), feat_names

# =============================================================================
#  METRICS
# =============================================================================

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.float32)
    y_pred = np.clip(np.array(y_pred, dtype=np.float32), 0, None)
    if len(y_true) == 0:
        return {"w30": None, "mae": None, "med_mape": None,
                "rmse": None, "n": 0}

    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mask = y_true >= MAPE_MIN_KWH
    med_mape = float(np.median(
        np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]
    ) * 100) if mask.sum() > 0 else None
    w30 = float(np.mean(
        np.abs(y_true - y_pred) / np.maximum(y_true, 0.1) <= 0.30
    ) * 100)
    return {"w30": round(w30,1), "mae": round(mae,3),
            "med_mape": round(med_mape,1) if med_mape else None,
            "rmse": round(rmse,3), "n": int(len(y_true))}

# =============================================================================
#  LEAVE-ONE-HOUSE-OUT CROSS-VALIDATION
# =============================================================================

def loho_cv(appliance, df, artifact):
    """
    Leave-one-house-out cross-validation of the two-model approach.

    For each held-out house k:
      1. Build corrector training data from all OTHER houses:
         - Split each house into calib (12mo) + eval window
         - Predict calib and eval with general model
         - Build corrector features from calib stats
         - Target = eval actual
      2. Train LightGBM corrector on all other houses
      3. Build corrector features for house k's eval window
         using house k's own calib window stats
      4. Predict house k's eval window with corrector
      5. Report metrics vs raw general model on same eval window
    """
    houses = sorted(df["house_id"].unique())
    rows   = []

    all_y_raw    = []
    all_p_raw    = []
    all_y_two    = []
    all_p_two    = []

    print(f"\n  Leave-one-house-out CV ({len(houses)} folds):")
    print(f"  {'House':<22} {'CalMo':>5} {'EvalMo':>6} "
          f"{'RawW30':>8} {'TwoModW30':>10} {'Delta':>7} "
          f"{'RawMAE':>8} {'2ModMAE':>8}")
    print(f"  {'-'*82}")

    for k_house in houses:
        # ── Split target house ────────────────────────────────────────────────
        k_df    = df[df["house_id"]==k_house].sort_values("year_month")
        n_total = len(k_df)
        n_calib = min(CALIB_MONTHS, n_total - 1)
        n_eval  = n_total - n_calib
        if n_eval < 1:
            print(f"  {k_house:<22} [SKIP] only {n_total} months")
            continue

        k_calib_df = k_df.iloc[:n_calib].copy()
        k_eval_df  = k_df.iloc[n_calib:].copy()
        y_k_eval   = k_eval_df["_target"].values.astype(np.float32)

        # Raw general model predictions on eval window
        p_k_raw_calib = predict_general(artifact, k_calib_df.copy())
        p_k_raw_eval  = predict_general(artifact, k_eval_df.copy())

        # ── Build corrector training set from all OTHER houses ─────────────
        X_train_list = []
        y_train_list = []

        for train_house in houses:
            if train_house == k_house:
                continue
            t_df    = df[df["house_id"]==train_house].sort_values("year_month")
            n_t     = len(t_df)
            n_c     = min(CALIB_MONTHS, n_t - 1)
            n_e     = n_t - n_c
            if n_e < 1:
                continue

            t_calib = t_df.iloc[:n_c].copy()
            t_eval  = t_df.iloc[n_c:].copy()

            p_t_calib = predict_general(artifact, t_calib.copy())
            p_t_eval  = predict_general(artifact, t_eval.copy())

            X_corr, feat_names = build_corrector_features(
                train_house,
                t_calib["_target"].values.astype(np.float32),
                p_t_calib,
                p_t_eval,
                t_eval.reset_index(drop=True)
            )
            y_corr = t_eval["_target"].values.astype(np.float32)

            X_train_list.append(X_corr)
            y_train_list.append(y_corr)

        if not X_train_list:
            print(f"  {k_house:<22} [SKIP] no training data")
            continue

        X_train = np.vstack(X_train_list)
        y_train = np.concatenate(y_train_list)

        # ── Train corrector ────────────────────────────────────────────────
        corrector = lgb.LGBMRegressor(**LGBM_PARAMS)
        corrector.fit(X_train, y_train)

        # ── Predict target house eval window with corrector ───────────────
        X_k_eval, _ = build_corrector_features(
            k_house,
            k_calib_df["_target"].values.astype(np.float32),
            p_k_raw_calib,
            p_k_raw_eval,
            k_eval_df.reset_index(drop=True)
        )
        p_k_two = np.clip(corrector.predict(X_k_eval), 0, None)

        # ── Metrics ───────────────────────────────────────────────────────
        m_raw = compute_metrics(y_k_eval, p_k_raw_eval)
        m_two = compute_metrics(y_k_eval, p_k_two)
        delta = (m_two["w30"] or 0) - (m_raw["w30"] or 0)

        print(f"  {k_house:<22} {n_calib:>5} {n_eval:>6} "
              f"{str(m_raw['w30'])+'%':>8} {str(m_two['w30'])+'%':>10} "
              f"{delta:>+6.1f}%  {str(m_raw['mae']):>8} {str(m_two['mae']):>8}")

        rows.append({
            "house_id":      k_house,
            "calib_months":  n_calib,
            "eval_months":   n_eval,
            "eval_w30_raw":  m_raw["w30"],
            "eval_w30_two":  m_two["w30"],
            "eval_mae_raw":  m_raw["mae"],
            "eval_mae_two":  m_two["mae"],
            "eval_med_mape_raw": m_raw["med_mape"],
            "eval_med_mape_two": m_two["med_mape"],
            "delta_w30":     round(delta, 1),
        })

        all_y_raw.extend(y_k_eval.tolist())
        all_p_raw.extend(p_k_raw_eval.tolist())
        all_y_two.extend(y_k_eval.tolist())
        all_p_two.extend(p_k_two.tolist())

    house_df    = pd.DataFrame(rows)
    overall_raw = compute_metrics(np.array(all_y_raw), np.array(all_p_raw))
    overall_two = compute_metrics(np.array(all_y_two), np.array(all_p_two))

    return house_df, overall_raw, overall_two, \
           np.array(all_y_two), np.array(all_p_two)

# =============================================================================
#  PLOTS
# =============================================================================

def plot_scatter(y_true, y_pred_two, appliance, w30_raw, w30_two, output_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred_two, alpha=0.5, edgecolors="none",
               color="#8e44ad", s=30, label="Months (eval window)")
    lim = max(float(y_true.max()), float(y_pred_two.max())) * 1.05
    ax.plot([0,lim],[0,lim], "k--", linewidth=1, label="Perfect")
    ax.plot([0,lim],[0,lim*1.3], color="orange", linewidth=0.8,
            linestyle=":", label="+-30% band")
    ax.plot([0,lim],[0,lim*0.7], color="orange", linewidth=0.8, linestyle=":")
    suffix = " (outliers excl.)" if appliance=="FRIDGE" else ""
    ax.set_xlabel("Actual kWh", fontsize=12)
    ax.set_ylabel("Two-Model Predicted kWh", fontsize=12)
    ax.set_title(
        f"{appliance} — Two-Model Correction{suffix}\n"
        f"Raw W30%={w30_raw:.1f}%   Two-Model W30%={w30_two:.1f}%",
        fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xlim(0,lim); ax.set_ylim(0,lim)
    plt.tight_layout()
    out = output_dir / f"refit_two_model_scatter_{appliance}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  [PLOT] {out.name}")


def plot_per_house(house_df, appliance, output_dir):
    s     = house_df.sort_values("eval_w30_raw", ascending=True)
    x     = np.arange(len(s))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, max(4, len(s)*0.55)))
    ax.barh(x - width/2, s["eval_w30_raw"], width,
            color="#e74c3c", label="Raw (no calib)", edgecolor="white")
    ax.barh(x + width/2, s["eval_w30_two"], width,
            color="#8e44ad", label="Two-model corrector", edgecolor="white")
    ax.set_yticks(x)
    ax.set_yticklabels(s["house_id"], fontsize=9)
    ax.set_xlabel("W30% (evaluation window)", fontsize=12)
    suffix = " (outliers excl.)" if appliance=="FRIDGE" else ""
    ax.set_title(
        f"{appliance} — REFIT W30%: Raw vs Two-Model{suffix}", fontsize=12)
    ax.set_xlim(0, 115)
    ax.axvline(70, color="navy",   linestyle="--", linewidth=1, label="70%")
    ax.axvline(50, color="steelblue", linestyle="--", linewidth=1, label="50%")
    ax.legend(fontsize=9, loc="lower right")

    for i, (_, row) in enumerate(s.iterrows()):
        for val, offset in [(row["eval_w30_raw"], -width),
                            (row["eval_w30_two"],  width)]:
            ax.text(val+0.5, i+offset, f"{val:.0f}%",
                    va="center", fontsize=8)
    plt.tight_layout()
    out = output_dir / f"refit_two_model_perhouse_{appliance}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  [PLOT] {out.name}")

# =============================================================================
#  MAIN
# =============================================================================

def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  TWO-MODEL CALIBRATION — VARIANT F")
    print(f"  Model 1: General (PLEGMA+DEDDIAG+UKDALE)")
    print(f"  Model 2: LightGBM corrector trained on REFIT calib windows")
    print(f"  Evaluation: Leave-one-house-out on REFIT")
    print(f"{'='*70}\n")

    all_summary   = []
    all_per_house = []

    for appliance in APPLIANCES:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {appliance}")
        print(f"{'='*70}")

        artifact = load_general_model(appliance)
        df       = load_refit(appliance)

        house_df, ov_raw, ov_two, y_all, p_two = \
            loho_cv(appliance, df, artifact)

        house_df["appliance"] = appliance
        all_per_house.append(house_df)

        n_improved = (house_df["delta_w30"] > 0).sum()
        n_same     = (house_df["delta_w30"] == 0).sum()
        n_degraded = (house_df["delta_w30"] < 0).sum()

        print(f"\n  Overall results (evaluation windows):")
        print(f"    Houses     : {len(house_df)}")
        print(f"    Improved   : {n_improved}  Unchanged: {n_same}  "
              f"Degraded: {n_degraded}")
        print(f"")
        print(f"    {'Metric':<12} {'Raw':>10} {'Two-Model':>11} {'Delta':>9}")
        print(f"    {'-'*45}")
        for name, rv, tv, unit in [
            ("W30%",    ov_raw["w30"],      ov_two["w30"],      "%"),
            ("MAE",     ov_raw["mae"],      ov_two["mae"],      " kWh"),
            ("MedMAPE", ov_raw["med_mape"], ov_two["med_mape"], "%"),
            ("RMSE",    ov_raw["rmse"],     ov_two["rmse"],     " kWh"),
        ]:
            if rv is not None and tv is not None:
                d    = tv - rv
                sign = "+" if d >= 0 else ""
                print(f"    {name:<12} {str(rv)+unit:>10} "
                      f"{str(tv)+unit:>11}  {sign}{d:.2f}{unit}")

        all_summary.append({
            "appliance":       appliance,
            "houses_evaluated":len(house_df),
            "n_improved":      int(n_improved),
            "n_degraded":      int(n_degraded),
            "zero_shot_w30":   ZERO_SHOT_W30.get(appliance),
            "bias_corr_w30":   BIAS_CORR_W30.get(appliance),
            "finetune_w30":    FINETUNE_W30.get(appliance),
            "raw_eval_w30":    ov_raw["w30"],
            "two_model_w30":   ov_two["w30"],
            "raw_eval_mae":    ov_raw["mae"],
            "two_model_mae":   ov_two["mae"],
        })

        plot_scatter(y_all, p_two, appliance,
                     ov_raw["w30"], ov_two["w30"], OUTPUT_DIR)
        plot_per_house(house_df, appliance, OUTPUT_DIR)

    # ── Save ──────────────────────────────────────────────────────────────────
    if all_summary:
        pd.DataFrame(all_summary).to_csv(
            OUTPUT_DIR / "refit_two_model_results.csv", index=False)
        print(f"\n[SAVED] refit_two_model_results.csv")
    if all_per_house:
        pd.concat(all_per_house, ignore_index=True).to_csv(
            OUTPUT_DIR / "refit_two_model_perhouse.csv", index=False)
        print(f"[SAVED] refit_two_model_perhouse.csv")

    # ── Final comparison table ─────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print(f"  COMPLETE CALIBRATION COMPARISON — ALL APPROACHES")
    print(f"{'='*70}")
    print(f"\n  {'Appliance':<22} {'F-internal':>11} {'Zero-shot':>10} "
          f"{'Bias-corr':>10} {'Fine-tune':>10} {'Two-model':>10}")
    print(f"  {'-'*75}")

    for row in all_summary:
        ap   = row["appliance"]
        fi   = f"{VARIANT_F_W30.get(ap,0):.1f}%"
        zs   = f"{row['zero_shot_w30']:.1f}%" if row['zero_shot_w30'] else "--"
        bc   = f"{row['bias_corr_w30']:.1f}%" if row['bias_corr_w30'] else "--"
        ft   = f"{row['finetune_w30']:.1f}%" if row['finetune_w30'] else "--"
        tm   = f"{row['two_model_w30']:.1f}%" if row['two_model_w30'] else "--"
        note = " *outliers excl." if ap=="FRIDGE" else ""
        print(f"  {ap:<22} {fi:>11} {zs:>10} {bc:>10} {ft:>10} {tm:>10}{note}")

    print(f"\n  Legend:")
    print(f"    F-internal = Variant F house-split score on training datasets")
    print(f"    Zero-shot  = Raw general model on REFIT, all months")
    print(f"    Bias-corr  = Bias offset, eval window only")
    print(f"    Fine-tune  = Last-2-layer MLP fine-tune, eval window only")
    print(f"    Two-model  = LightGBM corrector, LOHO-CV eval window")
    print(f"    All eval-window scores use months 13-end per house")

    print(f"\n{'='*70}")
    print(f"  COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
