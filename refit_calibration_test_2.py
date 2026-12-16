"""
=============================================================================
  REFIT CALIBRATION TEST — REDESIGNED
  ------------------------------------
  Tests Variant C models on REFIT with per-house bias correction.

  WHY BIAS CORRECTION (not weight fine-tuning):
    Fine-tuning on 6 months overfits — the model memorizes those months
    and loses generalization. Instead we learn a simple multiplicative
    scale + additive offset from calibration months, then apply it to
    all future predictions. This is stable with as few as 2-6 data points.

  Protocol per house:
    Months 1-6  → calibration: fit bias correction on general model errors
    Months 7+   → test: apply bias-corrected predictions

  Bias correction:
    For each calibration month: error_i = actual_i - predicted_i
    bias_offset = median(error_i)            — systematic over/under prediction
    bias_scale  = median(actual_i / max(predicted_i, 0.1))  — scale factor
    Final prediction = clip(scale * pred + offset, 0)

  Also tests: no calibration (general model only) as baseline.

  MODELS_DIR → model_results_C/models/  (Variant C — best production model)
  INPUT      → refit_preprocessed/
  OUTPUT     → refit_results_C/
=============================================================================
"""

import warnings
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

REFIT_DIR   = Path(r"W:\Projects\Grad Project\refit_preprocessed")
MODELS_DIR  = Path(r"W:\Projects\Grad Project\model_results_E\models")
OUTPUT_DIR  = Path(r"W:\Projects\Grad Project\refit_results_E")

CALIB_MONTHS = 6
MAPE_MIN_KWH = 0.5
APPLIANCES   = ["FRIDGE", "WASHING_MACHINE", "WATER_HEATER", "AC"]

torch.manual_seed(42)
np.random.seed(42)

# =============================================================================
#  MLP ARCHITECTURE (must match general_appliance_model_C.py)
# =============================================================================

class ApplianceMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=None, dropout=0.3):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        layers, in_dim = [], input_dim
        for i, h in enumerate(hidden_dims):
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU()]
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head     = nn.Linear(hidden_dims[-1], 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)

    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = False
        for p in self.head.parameters():     p.requires_grad = True

    def unfreeze_all(self):
        for p in self.parameters(): p.requires_grad = True

# =============================================================================
#  LOAD MODEL BUNDLE
# =============================================================================

def load_bundle(app_col):
    path = MODELS_DIR / f"model_{app_col}.pkl"
    if not path.exists():
        print(f"  [SKIP] No model: {path}")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

# =============================================================================
#  PREPARE REFIT DATA
# =============================================================================

def prepare_refit(app_col, bundle):
    candidates = [
        REFIT_DIR / f"combined_{app_col}_refit.csv",
        REFIT_DIR / f"combined_{app_col}.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        print(f"  [SKIP] No REFIT data for {app_col}")
        return None

    df = pd.read_csv(path)
    df["yearmonth"] = df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))
    df = df.sort_values(["house_id", "yearmonth"]).reset_index(drop=True)
    df = df.dropna(subset=["kwh_total"])

    feat_cols   = bundle["feat_cols"]
    scaler      = bundle["scaler"]
    medians     = bundle["medians"]
    house_means = bundle.get("house_means", {})

    for col in feat_cols:
        if col not in df.columns:
            df[col] = np.nan

    X = df[feat_cols].copy()
    lag_cols = [c for c in feat_cols if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]
    refit_hmeans = df.groupby("house_id")["kwh_total"].mean().to_dict()
    for col in lag_cols:
        for hid, hmean in refit_hmeans.items():
            mask = (df["house_id"] == hid) & X[col].isna()
            X.loc[mask, col] = hmean
    X = X.fillna(medians)
    X_scaled = scaler.transform(X)
    return df, X_scaled

# =============================================================================
#  PREDICT WITH GENERAL MODEL
# =============================================================================

def predict_general(bundle, X):
    if bundle["is_two_stage"]:
        clf  = bundle["classifier"]
        reg  = bundle["regressor"]
        prob = clf.predict_proba(X)[:, 1]
        if bundle.get("use_mlp", False):
            reg.eval()
            with torch.no_grad():
                preds = reg(torch.FloatTensor(X)).numpy()
        else:
            preds = reg.predict(X)
        preds = np.clip(preds, 0, None)
        preds[prob < 0.5] = 0.0
        return preds
    elif bundle.get("use_mlp", False):
        model = bundle["model"]
        model.eval()
        with torch.no_grad():
            return np.clip(model(torch.FloatTensor(X)).numpy(), 0, None)
    else:
        return np.clip(bundle["model"].predict(X), 0, None)

# =============================================================================
#  BIAS CORRECTION
# =============================================================================

# Thresholds for trusting the bias correction
SCALE_MIN        = 0.6    # below this: model overpredicts by >40%, don't trust
SCALE_MAX        = 1.8    # above this: model underpredicts by >44%, don't trust
MAX_OFFSET_RATIO = 0.5    # |offset| > 50% of mean actual → too large, don't trust
MAX_OFFSET_ABS   = 3.0    # |offset| > 3 kWh absolute → don't trust regardless


def fit_bias_correction(y_actual, y_pred):
    """
    Fit scale + offset correction from calibration months.
    Returns (scale, offset, is_reliable).
    is_reliable=False means fall back to general model unchanged.
    """
    y_actual = np.array(y_actual, dtype=float)
    y_pred   = np.array(y_pred,   dtype=float)

    errors = y_actual - y_pred
    offset = float(np.median(errors))

    valid = y_pred > 0.5
    if valid.sum() >= 2:
        ratios = y_actual[valid] / y_pred[valid]
        ratios = np.clip(ratios, 0.1, 10.0)
        scale  = float(np.median(ratios))
    else:
        scale = 1.0

    # Reliability check
    mean_actual     = float(np.mean(y_actual)) if len(y_actual) > 0 else 1.0
    offset_too_big  = (abs(offset) > MAX_OFFSET_RATIO * max(mean_actual, 0.1) or
                       abs(offset) > MAX_OFFSET_ABS)
    scale_too_far   = scale < SCALE_MIN or scale > SCALE_MAX

    is_reliable = not (offset_too_big or scale_too_far)
    return scale, offset, is_reliable


def apply_bias_correction(y_pred, scale, offset, is_reliable):
    """Apply correction only if reliable, otherwise return general predictions."""
    if not is_reliable:
        return np.array(y_pred)
    corrected = scale * np.array(y_pred) + offset
    return np.clip(corrected, 0, None)

# =============================================================================
#  METRICS
# =============================================================================

def w30_medmape(y_true, y_pred):
    mask = y_true >= MAPE_MIN_KWH
    if mask.sum() == 0:
        return np.nan, np.nan, 0
    mape = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]) * 100
    return float((mape <= 30).mean() * 100), float(np.median(mape)), int(mask.sum())

# =============================================================================
#  MAIN
# =============================================================================

def run_calibration():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  REFIT CALIBRATION TEST — VARIANT C MODELS")
    print(f"  Strategy: bias correction (scale + offset) from {CALIB_MONTHS} months")
    print(f"  Models from: {MODELS_DIR}")
    print(f"{'='*70}")

    all_summary = []

    for app_col in APPLIANCES:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {app_col}")
        print(f"{'='*70}")

        bundle = load_bundle(app_col)
        if bundle is None:
            continue

        result = prepare_refit(app_col, bundle)
        if result is None:
            continue
        df, X_all = result

        houses = sorted(df["house_id"].unique())
        print(f"  REFIT houses: {len(houses)}")
        print(f"  {'House':<22} {'Calib':>6} {'Test':>5}  "
              f"{'W30_gen':>8} {'W30_bc':>7} {'Δ':>7}  "
              f"{'scale':>6} {'offset':>7}  {'OK?':>4}")
        print(f"  {'-'*78}")

        all_rows = []

        for house_id in houses:
            mask      = (df["house_id"] == house_id).values
            house_df  = df[mask].sort_values("yearmonth").reset_index(drop=True)
            X_house   = X_all[mask]

            n_months = len(house_df)
            if n_months <= CALIB_MONTHS:
                print(f"  {house_id:<22} only {n_months}m — skip")
                continue

            X_calib = X_house[:CALIB_MONTHS]
            y_calib = house_df["kwh_total"].values[:CALIB_MONTHS].astype(float)
            X_test  = X_house[CALIB_MONTHS:]
            y_test  = house_df["kwh_total"].values[CALIB_MONTHS:].astype(float)
            test_df = house_df.iloc[CALIB_MONTHS:].reset_index(drop=True)

            # General model (no calibration)
            preds_gen   = predict_general(bundle, X_test)
            preds_calib = predict_general(bundle, X_calib)

            # Fit bias correction on calibration months
            scale, offset, is_reliable = fit_bias_correction(y_calib, preds_calib)

            # Apply to test predictions
            preds_bc = apply_bias_correction(preds_gen, scale, offset, is_reliable)

            w30_gen, med_gen, n = w30_medmape(y_test, preds_gen)
            w30_bc,  med_bc,  _ = w30_medmape(y_test, preds_bc)
            delta = w30_bc - w30_gen if not np.isnan(w30_bc) else np.nan

            rel_str = "✓" if is_reliable else "✗"
            print(f"  {house_id:<22} {CALIB_MONTHS:>6} {len(y_test):>5}  "
                  f"{w30_gen:>7.1f}% {w30_bc:>6.1f}% {delta:>+7.1f}%  "
                  f"{scale:>6.2f} {offset:>+7.2f}  {rel_str}")

            for i, (yt, yg, yb) in enumerate(zip(y_test, preds_gen, preds_bc)):
                mp_g = abs((yt-yg)/yt)*100 if yt >= MAPE_MIN_KWH else np.nan
                mp_b = abs((yt-yb)/yt)*100 if yt >= MAPE_MIN_KWH else np.nan
                all_rows.append({
                    "house_id"           : house_id,
                    "appliance"          : app_col,
                    "yearmonth"          : str(test_df.iloc[i]["yearmonth"]),
                    "actual_kwh"         : round(float(yt), 4),
                    "pred_general_kwh"   : round(float(yg), 4),
                    "pred_corrected_kwh" : round(float(yb), 4),
                    "mape_general_pct"   : round(float(mp_g), 1) if not np.isnan(mp_g) else np.nan,
                    "mape_corrected_pct" : round(float(mp_b), 1) if not np.isnan(mp_b) else np.nan,
                    "bias_scale"         : round(scale, 4),
                    "bias_offset"        : round(offset, 4),
                })

            all_summary.append({
                "appliance"        : app_col,
                "house_id"         : house_id,
                "n_calib"          : CALIB_MONTHS,
                "n_test"           : len(y_test),
                "w30_general"      : round(w30_gen, 1),
                "w30_corrected"    : round(w30_bc,  1),
                "delta_w30"        : round(delta, 1) if not np.isnan(delta) else np.nan,
                "medmape_general"  : round(med_gen, 1),
                "medmape_corrected": round(med_bc,  1),
                "bias_scale"       : round(scale, 4),
                "bias_offset"      : round(offset, 4),
                "correction_applied": is_reliable,
                "mae_general"      : round(float(mean_absolute_error(y_test, preds_gen)), 4),
                "mae_corrected"    : round(float(mean_absolute_error(y_test, preds_bc)),  4),
            })

        if all_rows:
            pd.DataFrame(all_rows).to_csv(
                OUTPUT_DIR / f"calibration_predictions_{app_col}.csv", index=False)

    # Summary
    if all_summary:
        summary_df = pd.DataFrame(all_summary)
        summary_df.to_csv(OUTPUT_DIR / "calibration_summary.csv", index=False)

        print(f"\n\n{'='*70}")
        print(f"  CALIBRATION SUMMARY")
        print(f"{'='*70}")

        for app in summary_df["appliance"].unique():
            sub = summary_df[summary_df["appliance"] == app]
            w30_gen = sub["w30_general"].mean()
            w30_bc  = sub["w30_corrected"].mean()
            delta   = sub["delta_w30"].mean()
            med_gen = sub["medmape_general"].mean()
            med_bc  = sub["medmape_corrected"].mean()
            n_pos   = (sub["delta_w30"] > 0).sum()
            n_neg   = (sub["delta_w30"] < 0).sum()
            n_zero  = (sub["delta_w30"] == 0).sum()

            print(f"\n  {app}")
            print(f"    General model:   W30%={w30_gen:.1f}%  MedMAPE={med_gen:.1f}%")
            print(f"    Bias corrected:  W30%={w30_bc:.1f}%  MedMAPE={med_bc:.1f}%")
            print(f"    ΔW30={delta:+.1f}%  "
                  f"improved={n_pos} houses  hurt={n_neg}  unchanged={n_zero}")

            # Per-house detail
            print(f"\n    {'House':<22} {'W30_gen':>8} {'W30_bc':>7} {'Δ':>7}  "
                  f"{'scale':>6} {'offset':>7}")
            print(f"    {'-'*60}")
            for _, r in sub.iterrows():
                print(f"    {r['house_id']:<22} {r['w30_general']:>7.1f}% "
                      f"{r['w30_corrected']:>6.1f}% {r['delta_w30']:>+7.1f}%  "
                      f"{r['bias_scale']:>6.2f} {r['bias_offset']:>+7.2f}")

    print(f"\n{'='*70}\n  CALIBRATION COMPLETE\n{'='*70}\n")


if __name__ == "__main__":
    run_calibration()
