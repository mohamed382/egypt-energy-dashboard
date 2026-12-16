"""
=============================================================================
  TWO-MODEL CORRECTOR — DIAGNOSTIC TESTS (T1–T5)
  -------------------------------------------------
  Runs 5 diagnostic tests to validate the two-model corrector before
  committing results to the thesis.

  T1 — Feature importance
       Which corrector features actually drive predictions?
       If gen_pred alone explains everything → corrector = fancy bias correction
       If house_mean_resid, calib_trend_slope, month matter → genuine learning

  T2 — Naive baseline comparison
       Compare two-model vs "predict calib mean for every eval month"
       If corrector barely beats this → not adding much value

  T3 — Calibration window length sensitivity
       Test 3, 6, 9, 12 months of calibration
       How quickly does the corrector converge to good performance?

  T4 — Corrector on training-set houses (Variant F test split)
       Load Variant F test houses from combined training CSVs
       Apply corrector trained on REFIT houses
       If it helps → corrector learns general correction patterns
       If it doesn't → corrector is REFIT-specific

  T5 — Degraded house error analysis
       For each house that degraded, break down:
         - month-by-month actual vs raw vs corrected predictions
         - over/under correction direction
         - whether small eval window is the root cause

  OUTPUT -> model_results_F/diagnostics/
    t1_feature_importance_{APP}.csv + .png
    t2_naive_baseline_{APP}.csv
    t3_calib_sensitivity_{APP}.png + .csv
    t4_training_houses_{APP}.csv
    t5_degraded_analysis_{APP}.csv + .png
    diagnostic_summary.txt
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
from scipy import stats as scipy_stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
np.random.seed(42)

# =============================================================================
#  MLP CLASS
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

BASE       = Path(r"W:\Projects\Grad Project")
MODELS_DIR = BASE / "model_results_F" / "models"
REFIT_DIR  = BASE / "refit_preprocessed"
COMBINED_DIR = BASE / "combined_data"
OUTPUT_DIR = BASE / "model_results_F" / "diagnostics"

REFIT_CSV = {
    "FRIDGE":          REFIT_DIR / "combined_FRIDGE_refit.csv",
    "WASHING_MACHINE": REFIT_DIR / "combined_WASHING_MACHINE_refit.csv",
}

# Per-dataset source paths for T4
DATASET_PATHS = {
    "PLEGMA": {
        "FRIDGE":          BASE / "preprocessed_data"    / "combined_FRIDGE.csv",
        "WASHING_MACHINE": BASE / "preprocessed_data"    / "combined_WASHING_MACHINE.csv",
    },
    "DEDDIAG": {
        "FRIDGE":          BASE / "deddiag_preprocessed" / "combined_FRIDGE_deddiag.csv",
        "WASHING_MACHINE": BASE / "deddiag_preprocessed" / "combined_WASHING_MACHINE_deddiag.csv",
    },
    "UKDALE": {
        "FRIDGE":          BASE / "ukdale_preprocessed"  / "combined_FRIDGE_ukdale.csv",
        "WASHING_MACHINE": BASE / "ukdale_preprocessed"  / "combined_WASHING_MACHINE_ukdale.csv",
    },
}

FRIDGE_OUTLIER_HOUSES = {
    "REFIT_House_01", "REFIT_House_04",
    "REFIT_House_16", "REFIT_House_17", "REFIT_House_19",
}

CALIB_MONTHS   = 12
MAPE_MIN_KWH   = 0.5
APPLIANCES     = ["FRIDGE", "WASHING_MACHINE"]
CALIB_LENGTHS  = [3, 6, 9, 12]   # T3 sensitivity test

LGBM_PARAMS = {
    "n_estimators": 200, "learning_rate": 0.05,
    "num_leaves": 8, "min_child_samples": 3,
    "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_lambda": 2.0, "random_state": 42, "verbose": -1,
}

FEAT_NAMES = [
    "gen_pred", "house_mean_actual", "house_mean_pred",
    "house_mean_resid", "house_std_actual", "house_std_resid",
    "house_cv", "house_bias_ratio", "calib_trend_slope",
    "month", "is_summer", "is_winter", "bias_corrected_pred",
]

# =============================================================================
#  SHARED: LOAD MODEL
# =============================================================================

def load_model(appliance):
    path = MODELS_DIR / f"{appliance}_best_F.pkl"
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    return artifact

# =============================================================================
#  SHARED: LOAD REFIT
# =============================================================================

def load_refit(appliance, exclude_outliers=True):
    df = pd.read_csv(REFIT_CSV[appliance])
    if "yearmonth" in df.columns:
        df = df.rename(columns={"yearmonth": "year_month"})
    df["_target"] = df["kwh_total"]
    df = df.dropna(subset=["_target"])
    df = df[df["_target"] >= 0]
    df = df.sort_values(["house_id","year_month"]).reset_index(drop=True)
    if appliance == "FRIDGE" and exclude_outliers:
        df = df[~df["house_id"].isin(FRIDGE_OUTLIER_HOUSES)]
    return df

# =============================================================================
#  SHARED: GENERAL MODEL PREDICT
# =============================================================================

def predict_general(artifact, df):
    feat_cols = artifact["feat_cols"]
    scaler    = artifact["scaler"]
    hm = df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    df = df.copy()
    if "house_mean_cons" not in df.columns:
        df = df.join(hm, on="house_id")
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0
    X = df[feat_cols].fillna(0).values.astype("float32")
    Xs = scaler.transform(X)
    kind = artifact["type"]
    if kind == "mlp":
        artifact["model"].eval()
        with torch.no_grad():
            p = artifact["model"](
                torch.tensor(Xs, dtype=torch.float32)).numpy()
        return np.clip(p, 0, None)
    elif kind == "two_stage":
        clf = artifact["clf"]
        rp  = np.clip(artifact["reg"].predict(Xs), 0, None)
        if clf is None:
            return rp
        prob = clf.predict_proba(Xs)[:, 1]
        return np.where(prob >= 0.5, rp, 0.0)
    elif kind == "lgbm":
        return np.clip(artifact["model"].predict(Xs), 0, None)

# =============================================================================
#  SHARED: BUILD CORRECTOR FEATURES
# =============================================================================

def build_features(calib_actual, calib_pred, eval_pred, eval_df, n_calib=None):
    ca, cp = np.array(calib_actual, dtype=float), np.array(calib_pred, dtype=float)
    if n_calib is not None:
        ca = ca[:n_calib]; cp = cp[:n_calib]

    hma  = float(np.mean(ca))
    hmp  = float(np.mean(cp))
    hmr  = float(np.mean(ca - cp))
    hsa  = float(np.std(ca))
    hsr  = float(np.std(ca - cp))
    hcv  = (hsa / hma * 100) if hma > 0.1 else 0.0
    hbr  = (hmr / hmp)       if hmp > 0.1 else 0.0
    if len(ca) > 2:
        slope, _ = np.polyfit(np.arange(len(ca), dtype=float), ca, 1)
    else:
        slope = 0.0

    rows = []
    for i, p in enumerate(eval_pred):
        row = eval_df.iloc[i]
        mo  = int(row["month"])       if "month"     in eval_df.columns else 0
        isu = int(row["is_summer"])   if "is_summer" in eval_df.columns else 0
        isw = int(row["is_winter"])   if "is_winter" in eval_df.columns else 0
        rows.append([
            float(p), hma, hmp, hmr, hsa, hsr, hcv, hbr, slope,
            float(mo), float(isu), float(isw), float(p) + hmr,
        ])
    return np.array(rows, dtype=np.float32)

# =============================================================================
#  SHARED: METRICS
# =============================================================================

def metrics(y_true, y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32), 0, None)
    if len(y) == 0:
        return {"w30": None, "mae": None, "med_mape": None, "rmse": None}
    mae  = float(mean_absolute_error(y, yp))
    rmse = float(np.sqrt(mean_squared_error(y, yp)))
    mask = y >= MAPE_MIN_KWH
    mmp  = float(np.median(np.abs(y[mask]-yp[mask])/y[mask])*100) \
           if mask.sum() > 0 else None
    w30  = float(np.mean(np.abs(y-yp)/np.maximum(y,0.1) <= 0.30)*100)
    return {"w30": round(w30,1), "mae": round(mae,3),
            "med_mape": round(mmp,1) if mmp else None,
            "rmse": round(rmse,3)}

# =============================================================================
#  SHARED: FULL LOHO-CV (returns corrector trained per fold for reuse)
# =============================================================================

def run_loho(appliance, df, artifact, n_calib=CALIB_MONTHS):
    houses  = sorted(df["house_id"].unique())
    results = []

    for k_house in houses:
        k_df      = df[df["house_id"]==k_house].sort_values("year_month")
        n_tot     = len(k_df)
        nc        = min(n_calib, n_tot - 1)
        ne        = n_tot - nc
        if ne < 1:
            continue

        k_cal   = k_df.iloc[:nc].copy()
        k_ev    = k_df.iloc[nc:].copy()
        y_k_ev  = k_ev["_target"].values.astype(np.float32)

        p_k_cal = predict_general(artifact, k_cal.copy())
        p_k_ev  = predict_general(artifact, k_ev.copy())

        # Build training data from other houses
        Xtr, ytr = [], []
        for th in houses:
            if th == k_house: continue
            t_df  = df[df["house_id"]==th].sort_values("year_month")
            nt    = len(t_df)
            ntc   = min(n_calib, nt - 1)
            nte   = nt - ntc
            if nte < 1: continue
            t_cal = t_df.iloc[:ntc].copy()
            t_ev  = t_df.iloc[ntc:].copy()
            p_tc  = predict_general(artifact, t_cal.copy())
            p_te  = predict_general(artifact, t_ev.copy())
            Xc    = build_features(
                t_cal["_target"].values, p_tc, p_te,
                t_ev.reset_index(drop=True), ntc)
            Xtr.append(Xc)
            ytr.append(t_ev["_target"].values.astype(np.float32))

        if not Xtr: continue
        corrector = lgb.LGBMRegressor(**LGBM_PARAMS)
        corrector.fit(np.vstack(Xtr), np.concatenate(ytr))

        Xke = build_features(
            k_cal["_target"].values, p_k_cal, p_k_ev,
            k_ev.reset_index(drop=True), nc)
        p_k_two = np.clip(corrector.predict(Xke), 0, None)

        # Naive baseline: predict calib mean for all eval months
        calib_mean = float(k_cal["_target"].mean())
        p_k_naive  = np.full(len(y_k_ev), calib_mean)

        # Bias correction
        bias       = float(np.mean(k_cal["_target"].values - p_k_cal))
        p_k_bias   = np.clip(p_k_ev + bias, 0, None)

        results.append({
            "house":    k_house,
            "n_calib":  nc,
            "n_eval":   ne,
            "y_eval":   y_k_ev,
            "p_raw":    p_k_ev,
            "p_two":    p_k_two,
            "p_naive":  p_k_naive,
            "p_bias":   p_k_bias,
            "corrector": corrector,
            "feat_imp": corrector.feature_importances_,
        })

    return results

# =============================================================================
#  T1 — FEATURE IMPORTANCE
# =============================================================================

def test_t1(appliance, results, out_dir):
    print(f"\n  [T1] Feature importance — {appliance}")

    # Average importance across all folds
    imps = np.array([r["feat_imp"] for r in results])
    mean_imp = imps.mean(axis=0)
    std_imp  = imps.std(axis=0)

    df_imp = pd.DataFrame({
        "feature":    FEAT_NAMES,
        "importance": np.round(mean_imp, 2),
        "std":        np.round(std_imp,  2),
    }).sort_values("importance", ascending=False)

    df_imp.to_csv(out_dir / f"t1_feature_importance_{appliance}.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#8e44ad" if i == 0 else "#3498db"
              for i in range(len(df_imp))]
    ax.barh(df_imp["feature"][::-1], df_imp["importance"][::-1],
            xerr=df_imp["std"][::-1], color=colors[::-1],
            edgecolor="white", height=0.6, capsize=3)
    ax.set_xlabel("Mean Feature Importance (LightGBM gain)", fontsize=11)
    ax.set_title(f"T1: Corrector Feature Importance — {appliance}",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Annotate top feature with interpretation
    top = df_imp.iloc[0]
    note = {
        "gen_pred":          "Raw prediction dominates → corrector scales it",
        "house_mean_resid":  "Bias signal dominates → corrector learns offsets",
        "bias_corrected_pred": "Naive bias correction dominates → minimal added value",
        "house_mean_actual": "Consumption level dominates → scale correction",
    }.get(top["feature"], "See table for interpretation")
    ax.set_title(
        f"T1: Corrector Feature Importance — {appliance}\n"
        f"Top feature: {top['feature']} ({note})",
        fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / f"t1_feature_importance_{appliance}.png", dpi=150)
    plt.close(fig)

    print(f"    Top 5 features:")
    for _, row in df_imp.head(5).iterrows():
        print(f"      {row['feature']:<28} imp={row['importance']:.2f} "
              f"std={row['std']:.2f}")

    # Key interpretation
    top_feat  = df_imp.iloc[0]["feature"]
    top_share = df_imp.iloc[0]["importance"] / df_imp["importance"].sum() * 100
    if top_feat in ("gen_pred", "bias_corrected_pred") and top_share > 50:
        verdict = ("WARNING: corrector is heavily driven by raw prediction alone "
                   f"({top_share:.0f}% of importance). "
                   "May not add much beyond bias correction.")
    elif top_feat == "house_mean_resid" and top_share > 40:
        verdict = (f"Corrector primarily uses bias signal ({top_share:.0f}%). "
                   "Similar to bias correction but in a learned way.")
    else:
        verdict = ("Corrector uses multiple features — genuine multi-factor "
                   "learning beyond simple bias correction.")
    print(f"    Verdict: {verdict}")
    return df_imp, verdict

# =============================================================================
#  T2 — NAIVE BASELINE COMPARISON
# =============================================================================

def test_t2(appliance, results, out_dir):
    print(f"\n  [T2] Naive baseline comparison — {appliance}")

    rows = []
    all_y, all_raw, all_two, all_naive, all_bias = [], [], [], [], []

    for r in results:
        m_raw   = metrics(r["y_eval"], r["p_raw"])
        m_two   = metrics(r["y_eval"], r["p_two"])
        m_naive = metrics(r["y_eval"], r["p_naive"])
        m_bias  = metrics(r["y_eval"], r["p_bias"])

        rows.append({
            "house":        r["house"],
            "n_eval":       r["n_eval"],
            "calib_mean":   round(float(np.mean(r["y_eval"][:r["n_calib"]]
                            if r["n_calib"] < len(r["y_eval"])
                            else r["y_eval"])), 2),
            "w30_raw":      m_raw["w30"],
            "w30_naive":    m_naive["w30"],
            "w30_bias":     m_bias["w30"],
            "w30_two":      m_two["w30"],
            "mae_raw":      m_raw["mae"],
            "mae_naive":    m_naive["mae"],
            "mae_bias":     m_bias["mae"],
            "mae_two":      m_two["mae"],
            "two_vs_naive": round((m_two["w30"] or 0)
                                  - (m_naive["w30"] or 0), 1),
            "two_vs_bias":  round((m_two["w30"] or 0)
                                  - (m_bias["w30"] or 0), 1),
        })
        all_y.extend(r["y_eval"].tolist())
        all_raw.extend(r["p_raw"].tolist())
        all_two.extend(r["p_two"].tolist())
        all_naive.extend(r["p_naive"].tolist())
        all_bias.extend(r["p_bias"].tolist())

    df_t2 = pd.DataFrame(rows)
    df_t2.to_csv(out_dir / f"t2_naive_baseline_{appliance}.csv", index=False)

    ov_raw   = metrics(all_y, all_raw)
    ov_two   = metrics(all_y, all_two)
    ov_naive = metrics(all_y, all_naive)
    ov_bias  = metrics(all_y, all_bias)

    print(f"    {'Method':<20} {'W30%':>8} {'MAE':>8}")
    print(f"    {'-'*40}")
    for name, ov in [("Raw (no calib)",   ov_raw),
                     ("Naive (calib mean)", ov_naive),
                     ("Bias correction",   ov_bias),
                     ("Two-model",         ov_two)]:
        print(f"    {name:<20} {str(ov['w30'])+'%':>8} "
              f"{str(ov['mae'])+' kWh':>8}")

    gap_two_naive = (ov_two["w30"] or 0) - (ov_naive["w30"] or 0)
    gap_two_bias  = (ov_two["w30"] or 0) - (ov_bias["w30"]  or 0)
    if gap_two_naive < 3:
        verdict = (f"WARNING: two-model only +{gap_two_naive:.1f}% over naive baseline. "
                   "Corrector adds minimal value beyond predicting the mean.")
    elif gap_two_naive < 8:
        verdict = (f"Two-model +{gap_two_naive:.1f}% over naive. Moderate added value.")
    else:
        verdict = (f"Two-model +{gap_two_naive:.1f}% over naive. "
                   "Genuine learning beyond simple mean prediction.")

    print(f"    Two-model vs naive : {gap_two_naive:+.1f}%")
    print(f"    Two-model vs bias  : {gap_two_bias:+.1f}%")
    print(f"    Verdict: {verdict}")
    return df_t2, ov_raw, ov_two, ov_naive, ov_bias, verdict

# =============================================================================
#  T3 — CALIBRATION WINDOW SENSITIVITY
# =============================================================================

def test_t3(appliance, df, artifact, out_dir):
    print(f"\n  [T3] Calibration window sensitivity — {appliance}")
    print(f"    Testing calib lengths: {CALIB_LENGTHS} months")

    sensitivity = []
    for cl in CALIB_LENGTHS:
        print(f"    Running LOHO with n_calib={cl}...")
        results = run_loho(appliance, df, artifact, n_calib=cl)
        if not results:
            continue
        all_y = np.concatenate([r["y_eval"] for r in results])
        all_p = np.concatenate([r["p_two"]  for r in results])
        m = metrics(all_y, all_p)
        sensitivity.append({
            "calib_months": cl,
            "w30":          m["w30"],
            "mae":          m["mae"],
            "med_mape":     m["med_mape"],
            "n_houses":     len(results),
        })
        print(f"      n_calib={cl:>2}  W30%={m['w30']}%  MAE={m['mae']} kWh")

    df_t3 = pd.DataFrame(sensitivity)
    df_t3.to_csv(out_dir / f"t3_calib_sensitivity_{appliance}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    col = "#8e44ad"

    axes[0].plot(df_t3["calib_months"], df_t3["w30"],
                 marker="o", color=col, linewidth=2, markersize=8)
    axes[0].set_xlabel("Calibration months", fontsize=11)
    axes[0].set_ylabel("W30%", fontsize=11)
    axes[0].set_title(f"T3: W30% vs Calibration Length — {appliance}",
                      fontsize=11, fontweight="bold")
    axes[0].set_xticks(CALIB_LENGTHS)
    axes[0].grid(alpha=0.3)
    for x, y in zip(df_t3["calib_months"], df_t3["w30"]):
        axes[0].annotate(f"{y}%", (x, y),
                         textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=9)

    axes[1].plot(df_t3["calib_months"], df_t3["mae"],
                 marker="s", color="#e74c3c", linewidth=2, markersize=8)
    axes[1].set_xlabel("Calibration months", fontsize=11)
    axes[1].set_ylabel("MAE (kWh)", fontsize=11)
    axes[1].set_title(f"T3: MAE vs Calibration Length — {appliance}",
                      fontsize=11, fontweight="bold")
    axes[1].set_xticks(CALIB_LENGTHS)
    axes[1].grid(alpha=0.3)
    for x, y in zip(df_t3["calib_months"], df_t3["mae"]):
        axes[1].annotate(f"{y}", (x, y),
                         textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_dir / f"t3_calib_sensitivity_{appliance}.png", dpi=150)
    plt.close(fig)

    # Find minimum useful calib length (within 5% of 12-month W30%)
    w30_12 = df_t3[df_t3["calib_months"]==12]["w30"].values
    if len(w30_12) > 0:
        threshold = float(w30_12[0]) - 5.0
        sufficient = df_t3[df_t3["w30"] >= threshold]["calib_months"].min()
        verdict = (f"Minimum calibration length for within-5% of 12-month "
                   f"performance: {sufficient} months.")
    else:
        verdict = "Could not determine minimum calibration length."
    print(f"    Verdict: {verdict}")
    return df_t3, verdict

# =============================================================================
#  T4 — CORRECTOR ON TRAINING-SET HOUSES
# =============================================================================

def test_t4(appliance, refit_df, artifact, out_dir):
    print(f"\n  [T4] Corrector on training-set houses — {appliance}")

    # Train corrector on ALL REFIT houses (no LOHO — we want full corrector)
    houses = sorted(refit_df["house_id"].unique())
    Xtr, ytr = [], []
    for h in houses:
        hdf   = refit_df[refit_df["house_id"]==h].sort_values("year_month")
        ntot  = len(hdf)
        nc    = min(CALIB_MONTHS, ntot - 1)
        ne    = ntot - nc
        if ne < 1: continue
        h_cal = hdf.iloc[:nc].copy()
        h_ev  = hdf.iloc[nc:].copy()
        p_c   = predict_general(artifact, h_cal.copy())
        p_e   = predict_general(artifact, h_ev.copy())
        Xc    = build_features(h_cal["_target"].values, p_c, p_e,
                               h_ev.reset_index(drop=True), nc)
        Xtr.append(Xc)
        ytr.append(h_ev["_target"].values.astype(np.float32))

    if not Xtr:
        print("    [SKIP] No REFIT training data available.")
        return pd.DataFrame()

    corrector = lgb.LGBMRegressor(**LGBM_PARAMS)
    corrector.fit(np.vstack(Xtr), np.concatenate(ytr))
    print(f"    Corrector trained on {len(Xtr)} REFIT houses")

    # Now apply to training-set test houses
    rows = []
    for ds_name, ds_paths in DATASET_PATHS.items():
        path = ds_paths.get(appliance)
        if path is None or not path.exists():
            continue

        df_ds = pd.read_csv(path)
        if "yearmonth" in df_ds.columns:
            df_ds = df_ds.rename(columns={"yearmonth": "year_month"})
        kwh_col = "kwh_total" if "kwh_total" in df_ds.columns else \
                  next((c for c in df_ds.columns if c.lower()=="kwh"), None)
        if kwh_col is None: continue
        df_ds["_target"] = pd.to_numeric(df_ds[kwh_col], errors="coerce")
        df_ds = df_ds.dropna(subset=["_target"])
        df_ds = df_ds[df_ds["_target"] >= 0]
        df_ds = df_ds.sort_values(["house_id","year_month"]).reset_index(drop=True)

        # Use 20% of houses as test (same as Variant F)
        all_h   = sorted(df_ds["house_id"].unique())
        import math
        n_test  = max(1, math.ceil(len(all_h) * 0.20))
        n_test  = min(n_test, len(all_h) - 1)
        np.random.seed(42)
        test_h  = list(np.random.choice(all_h, size=n_test, replace=False))

        for h in test_h:
            hdf  = df_ds[df_ds["house_id"]==h].sort_values("year_month")
            ntot = len(hdf)
            nc   = min(CALIB_MONTHS, ntot - 1)
            ne   = ntot - nc
            if ne < 1: continue

            h_cal = hdf.iloc[:nc].copy()
            h_ev  = hdf.iloc[nc:].copy()
            y_ev  = h_ev["_target"].values.astype(np.float32)
            p_c   = predict_general(artifact, h_cal.copy())
            p_e   = predict_general(artifact, h_ev.copy())
            Xke   = build_features(h_cal["_target"].values, p_c, p_e,
                                   h_ev.reset_index(drop=True), nc)
            p_two = np.clip(corrector.predict(Xke), 0, None)
            bias  = float(np.mean(h_cal["_target"].values - p_c))
            p_bias = np.clip(p_e + bias, 0, None)

            m_raw  = metrics(y_ev, p_e)
            m_two  = metrics(y_ev, p_two)
            m_bias = metrics(y_ev, p_bias)
            rows.append({
                "dataset":      ds_name,
                "house":        h,
                "n_eval":       ne,
                "w30_raw":      m_raw["w30"],
                "w30_bias":     m_bias["w30"],
                "w30_two":      m_two["w30"],
                "mae_raw":      m_raw["mae"],
                "mae_two":      m_two["mae"],
                "delta_w30":    round((m_two["w30"] or 0)
                                      - (m_raw["w30"] or 0), 1),
            })

    if not rows:
        print("    [SKIP] No training-set test houses found.")
        return pd.DataFrame()

    df_t4 = pd.DataFrame(rows)
    df_t4.to_csv(out_dir / f"t4_training_houses_{appliance}.csv", index=False)

    print(f"    Results across {len(df_t4)} training-set test houses:")
    print(f"    {'Dataset':<12} {'Houses':>6} {'Raw W30':>8} "
          f"{'Two W30':>9} {'Avg Delta':>10}")
    print(f"    {'-'*50}")
    for ds, grp in df_t4.groupby("dataset"):
        print(f"    {ds:<12} {len(grp):>6} "
              f"{grp['w30_raw'].mean():>7.1f}% "
              f"{grp['w30_two'].mean():>8.1f}% "
              f"{grp['delta_w30'].mean():>+9.1f}%")

    overall_delta = df_t4["delta_w30"].mean()
    if overall_delta > 3:
        verdict = (f"Corrector generalizes to training-set houses "
                   f"(avg +{overall_delta:.1f}% W30%). "
                   "Correction patterns transfer across datasets.")
    elif overall_delta > -3:
        verdict = (f"Corrector neutral on training-set houses "
                   f"(avg {overall_delta:+.1f}% W30%). "
                   "REFIT-specific patterns, not universal.")
    else:
        verdict = (f"Corrector HURTS training-set houses "
                   f"(avg {overall_delta:+.1f}% W30%). "
                   "Overfit to REFIT distribution.")
    print(f"    Verdict: {verdict}")
    return df_t4, verdict

# =============================================================================
#  T5 — DEGRADED HOUSE ANALYSIS
# =============================================================================

def test_t5(appliance, results, out_dir):
    print(f"\n  [T5] Degraded house analysis — {appliance}")

    degraded = [r for r in results
                if (metrics(r["y_eval"], r["p_two"])["w30"] or 0) <
                   (metrics(r["y_eval"], r["p_raw"])["w30"] or 0)]

    if not degraded:
        print("    No degraded houses — all improved or unchanged.")
        return pd.DataFrame()

    all_rows = []
    n_plots  = len(degraded)
    fig, axes = plt.subplots(n_plots, 1,
                             figsize=(13, 4.5 * n_plots),
                             squeeze=False)
    fig.suptitle(f"T5: Degraded House Analysis — {appliance}",
                 fontsize=13, fontweight="bold")

    for i, r in enumerate(degraded):
        ax      = axes[i][0]
        house   = r["house"]
        y       = r["y_eval"]
        p_raw   = r["p_raw"]
        p_two   = r["p_two"]
        p_bias  = r["p_bias"]
        n_ev    = len(y)
        x       = range(n_ev)

        m_raw  = metrics(y, p_raw)
        m_two  = metrics(y, p_two)
        m_bias = metrics(y, p_bias)

        ax.plot(x, y,     "white",  linewidth=2,   marker="o", ms=5,
                label=f"Actual (mean={y.mean():.1f})")
        ax.plot(x, p_raw, "#3498db", linewidth=1.5, marker="s", ms=4,
                linestyle="--",
                label=f"Raw W30={m_raw['w30']}%")
        ax.plot(x, p_two, "#8e44ad", linewidth=1.5, marker="^", ms=4,
                linestyle="-.",
                label=f"Two-model W30={m_two['w30']}%")
        ax.plot(x, p_bias,"#e74c3c", linewidth=1.0, marker="x", ms=4,
                linestyle=":",
                label=f"Bias-corr W30={m_bias['w30']}%")

        # Shade over/under correction
        over  = p_two > y * 1.30
        under = p_two < y * 0.70
        for j in range(n_ev):
            if over[j]:
                ax.axvspan(j-0.4, j+0.4, alpha=0.15, color="#e74c3c",
                           label="_over")
            if under[j]:
                ax.axvspan(j-0.4, j+0.4, alpha=0.15, color="#3498db",
                           label="_under")

        ax.set_title(
            f"{house}  |  n_eval={n_ev}  "
            f"Raw→{m_raw['w30']}%  Two→{m_two['w30']}%  "
            f"Delta={m_two['w30']-m_raw['w30']:+.1f}%",
            fontsize=10, fontweight="bold")
        ax.set_ylabel("kWh / month")
        ax.set_xticks(range(n_ev))
        ax.set_xticklabels([f"M{j+1}" for j in range(n_ev)], fontsize=8)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
        ax.set_facecolor("#1a1d27")
        fig.patch.set_facecolor("#0f1117")

        # Diagnose
        over_pct  = over.mean()  * 100
        under_pct = under.mean() * 100
        if n_ev <= 3:
            diagnosis = "Small eval window (<=3 months) — W30 metric unreliable"
        elif over_pct > 40:
            diagnosis = f"Over-correction: {over_pct:.0f}% months predicted >130% actual"
        elif under_pct > 40:
            diagnosis = f"Under-correction: {under_pct:.0f}% months predicted <70% actual"
        else:
            diagnosis = "Mixed errors — no dominant direction"

        print(f"    {house}: raw={m_raw['w30']}% two={m_two['w30']}% "
              f"n_eval={n_ev}  → {diagnosis}")
        all_rows.append({
            "house":        house,
            "n_eval":       n_ev,
            "w30_raw":      m_raw["w30"],
            "w30_two":      m_two["w30"],
            "w30_bias":     m_bias["w30"],
            "delta_w30":    round((m_two["w30"] or 0) - (m_raw["w30"] or 0), 1),
            "pct_over_corrected":  round(over_pct, 1),
            "pct_under_corrected": round(under_pct, 1),
            "diagnosis":    diagnosis,
        })

    plt.tight_layout()
    fig.savefig(out_dir / f"t5_degraded_analysis_{appliance}.png",
                dpi=130, bbox_inches="tight")
    plt.close(fig)

    df_t5 = pd.DataFrame(all_rows)
    df_t5.to_csv(out_dir / f"t5_degraded_analysis_{appliance}.csv", index=False)
    return df_t5

# =============================================================================
#  MAIN
# =============================================================================

def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_lines = []

    print(f"\n{'='*70}")
    print(f"  TWO-MODEL CORRECTOR — DIAGNOSTIC TESTS T1-T5")
    print(f"{'='*70}")

    for appliance in APPLIANCES:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {appliance}")
        print(f"{'='*70}")

        artifact = load_model(appliance)
        df       = load_refit(appliance)
        print(f"  REFIT {appliance}: {df['house_id'].nunique()} houses, "
              f"{len(df)} months")

        # Run full LOHO once to get per-fold correctors and results
        print(f"\n  Running LOHO (12-month calib) for T1/T2/T5...")
        results_12 = run_loho(appliance, df, artifact, n_calib=12)

        summary_lines.append(f"\n{'='*60}")
        summary_lines.append(f"APPLIANCE: {appliance}")
        summary_lines.append(f"{'='*60}")

        # T1
        df_imp, v1 = test_t1(appliance, results_12, OUTPUT_DIR)
        summary_lines.append(f"\nT1 Feature Importance:")
        summary_lines.append(f"  Top feature: {df_imp.iloc[0]['feature']} "
                             f"(imp={df_imp.iloc[0]['importance']:.2f})")
        summary_lines.append(f"  Verdict: {v1}")

        # T2
        df_t2, ov_raw, ov_two, ov_naive, ov_bias, v2 = \
            test_t2(appliance, results_12, OUTPUT_DIR)
        summary_lines.append(f"\nT2 Naive Baseline:")
        summary_lines.append(f"  Raw={ov_raw['w30']}%  Naive={ov_naive['w30']}%  "
                             f"Bias={ov_bias['w30']}%  Two={ov_two['w30']}%")
        summary_lines.append(f"  Verdict: {v2}")

        # T3
        df_t3, v3 = test_t3(appliance, df, artifact, OUTPUT_DIR)
        summary_lines.append(f"\nT3 Calibration Sensitivity:")
        for _, row in df_t3.iterrows():
            summary_lines.append(
                f"  {int(row['calib_months'])} months → W30={row['w30']}%")
        summary_lines.append(f"  Verdict: {v3}")

        # T4
        t4_result = test_t4(appliance, df, artifact, OUTPUT_DIR)
        if isinstance(t4_result, tuple):
            df_t4, v4 = t4_result
            summary_lines.append(f"\nT4 Training-Set Generalization:")
            if len(df_t4) > 0:
                summary_lines.append(
                    f"  Avg delta W30 on training houses: "
                    f"{df_t4['delta_w30'].mean():+.1f}%")
            summary_lines.append(f"  Verdict: {v4}")
        else:
            summary_lines.append(f"\nT4: No training-set data loaded.")

        # T5
        df_t5 = test_t5(appliance, results_12, OUTPUT_DIR)
        summary_lines.append(f"\nT5 Degraded House Analysis:")
        if len(df_t5) > 0:
            for _, row in df_t5.iterrows():
                summary_lines.append(
                    f"  {row['house']}: {row['diagnosis']} "
                    f"(delta={row['delta_w30']:+.1f}%)")
        else:
            summary_lines.append("  No degraded houses.")

    # Save summary
    summary_text = "\n".join(summary_lines)
    with open(OUTPUT_DIR / "diagnostic_summary.txt", "w", encoding="utf-8") as f:
        f.write("TWO-MODEL CORRECTOR DIAGNOSTIC SUMMARY\n")
        f.write("="*60 + "\n")
        f.write(summary_text)
    print(f"\n[SAVED] diagnostic_summary.txt")

    print(f"\n{'='*70}")
    print(f"  ALL DIAGNOSTICS COMPLETE")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}")
    print(summary_text)


if __name__ == "__main__":
    run()
