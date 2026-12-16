"""
=============================================================================
  REFIT FRIDGE FINE-TUNING CALIBRATION — VARIANT F
  --------------------------------------------------
  Appliance  : FRIDGE only (MLP model)
  Method     : Last-two-layer fine-tuning with early stopping
  Outliers   : 5 houses excluded (same as refit_eval_F.py)

  Per-house protocol:
    Calibration window = first 12 months (sorted chronologically)
      ├── Fine-tune set  : months 1–9   (update last two layers)
      └── Val set        : months 10–12 (early stopping)
    Evaluation window   : months 13–end (never seen during fine-tuning)

  Fine-tuning details:
    - Layers frozen   : all except last two linear layers
      (Linear(64→32) + ReLU + Dropout  and  Linear(32→1))
    - Optimizer       : Adam, lr=1e-4 (10x lower than training)
    - Loss            : HuberLoss(delta=1.0)
    - Max epochs      : 200
    - Early stopping  : patience=20, monitor val W30%
    - Batch size      : full batch (9 samples — too small for mini-batch)
    - Model restored  : best val-epoch weights used for evaluation

  Comparison reported per house:
    Raw W30      = raw model, eval window (no calibration)
    Bias W30     = bias offset correction, eval window
    FT W30       = fine-tuned model, eval window

  OUTPUT → model_results_F/
    refit_ft_fridge_results.csv
    refit_ft_fridge_perhouse.csv
    refit_ft_fridge_scatter.png
    refit_ft_fridge_perhouse.png
=============================================================================
"""

import copy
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
torch.manual_seed(42)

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

REFIT_FRIDGE_CSV = REFIT_DIR / "combined_FRIDGE_refit.csv"

FRIDGE_OUTLIER_HOUSES = {
    "REFIT_House_01",
    "REFIT_House_04",
    "REFIT_House_16",
    "REFIT_House_17",
    "REFIT_House_19",
}

CALIB_MONTHS   = 12    # total calibration window
FT_MONTHS      = 9     # months used for fine-tuning
VAL_MONTHS     = 3     # months used for early stopping (months 10-12)
MAX_EPOCHS     = 200
PATIENCE       = 20
FT_LR          = 1e-4  # conservative — 10x lower than original training LR
MAPE_MIN_KWH   = 0.5

# Reference scores
ZERO_SHOT_W30  = 64.3   # from refit_eval_F.py (outliers excluded)
BIAS_CORR_W30  = 44.2   # from refit_calib_F.py eval window (outliers excluded)

# =============================================================================
#  LOAD MODEL — returns a fresh deep copy each call to avoid cross-house leakage
# =============================================================================

def load_model_artifact():
    path = MODELS_DIR / "FRIDGE_best_F.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    print(f"  Loaded FRIDGE_best_F.pkl  "
          f"(type={artifact['type']}, "
          f"datasets={artifact['datasets']}, "
          f"features={len(artifact['feat_cols'])})")
    return artifact

# =============================================================================
#  LOAD REFIT FRIDGE
# =============================================================================

def load_refit_fridge():
    if not REFIT_FRIDGE_CSV.exists():
        raise FileNotFoundError(f"REFIT CSV not found: {REFIT_FRIDGE_CSV}")

    df = pd.read_csv(REFIT_FRIDGE_CSV)
    if "yearmonth" in df.columns and "year_month" not in df.columns:
        df = df.rename(columns={"yearmonth": "year_month"})

    df["_target"] = df["kwh_total"]
    df = df.dropna(subset=["_target"])
    df = df[df["_target"] >= 0]
    df = df.sort_values(["house_id", "year_month"]).reset_index(drop=True)

    before = df["house_id"].nunique()
    df = df[~df["house_id"].isin(FRIDGE_OUTLIER_HOUSES)]
    dropped = before - df["house_id"].nunique()
    print(f"  Outlier exclusion: {dropped} house(s) removed")
    print(f"  REFIT FRIDGE: {df['house_id'].nunique()} houses, "
          f"{len(df)} months, mean={df['_target'].mean():.2f} kWh")
    return df

# =============================================================================
#  FEATURE ALIGNMENT
# =============================================================================

def align_features(df, feat_cols):
    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        for c in missing:
            df[c] = 0.0
    return df[feat_cols].fillna(0).values.astype("float32")

# =============================================================================
#  RAW PREDICTION (no fine-tuning)
# =============================================================================

def predict_raw(model, scaler, X_raw):
    X_scaled = scaler.transform(X_raw)
    model.eval()
    with torch.no_grad():
        preds = model(
            torch.tensor(X_scaled, dtype=torch.float32)
        ).numpy()
    return np.clip(preds, 0, None)

# =============================================================================
#  FREEZE ALL EXCEPT LAST TWO LAYERS
#  ApplianceMLP.net is a Sequential:
#    [0] Linear(input→128)  [1] ReLU  [2] Dropout
#    [3] Linear(128→64)     [4] ReLU  [5] Dropout
#    [6] Linear(64→32)      [7] ReLU  [8] Dropout   ← unfreeze from here
#    [9] Linear(32→1)                               ← unfreeze
# =============================================================================

def freeze_except_last_two(model):
    """Freeze all layers except Linear(64→32) block and Linear(32→1)."""
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last two linear layers: indices 6,7,8 and 9
    for idx in [6, 7, 8, 9]:
        for param in model.net[idx].parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    return trainable, total

# =============================================================================
#  W30 ON TENSOR (used inside training loop for early stopping)
# =============================================================================

def w30_score(y_true_np, y_pred_np):
    y_true = np.array(y_true_np, dtype=np.float32)
    y_pred = np.clip(np.array(y_pred_np, dtype=np.float32), 0, None)
    return float(np.mean(
        np.abs(y_true - y_pred) / np.maximum(y_true, 0.1) <= 0.30
    ) * 100)

# =============================================================================
#  FINE-TUNE ONE HOUSE
# =============================================================================

def fine_tune_house(base_model, scaler, X_ft_raw, y_ft,
                    X_val_raw, y_val, house_id):
    """
    Fine-tune a deep copy of base_model on this house's ft months.
    Returns the fine-tuned model at best val epoch.
    """
    # Deep copy so each house starts from the same base weights
    model = copy.deepcopy(base_model)
    trainable, total = freeze_except_last_two(model)

    # Scale features using training scaler (do not refit)
    X_ft  = torch.tensor(scaler.transform(X_ft_raw),  dtype=torch.float32)
    X_val = torch.tensor(scaler.transform(X_val_raw), dtype=torch.float32)
    y_ft_t  = torch.tensor(y_ft,  dtype=torch.float32)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=FT_LR, weight_decay=1e-4
    )
    criterion = nn.HuberLoss(delta=1.0)

    best_val_w30   = -1.0
    best_weights   = copy.deepcopy(model.state_dict())
    patience_count = 0
    best_epoch     = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_ft), y_ft_t)
        loss.backward()
        optimizer.step()

        # Validation W30
        model.eval()
        with torch.no_grad():
            val_preds = np.clip(model(X_val).numpy(), 0, None)
        val_w30 = w30_score(y_val, val_preds)

        if val_w30 > best_val_w30:
            best_val_w30 = val_w30
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch   = epoch + 1
            patience_count = 0
        else:
            patience_count += 1

        if patience_count >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    model.eval()
    return model, best_epoch, best_val_w30, trainable

# =============================================================================
#  METRICS
# =============================================================================

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.float32)
    y_pred = np.clip(np.array(y_pred, dtype=np.float32), 0, None)

    if len(y_true) == 0:
        return {"mae": None, "rmse": None, "med_mape": None,
                "w30": None, "n": 0}

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mask = y_true >= MAPE_MIN_KWH
    med_mape = float(np.median(
        np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]
    ) * 100) if mask.sum() > 0 else None

    w30 = float(np.mean(
        np.abs(y_true - y_pred) / np.maximum(y_true, 0.1) <= 0.30
    ) * 100)

    return {
        "mae":      round(float(mae), 3),
        "rmse":     round(float(rmse), 3),
        "med_mape": round(med_mape, 1) if med_mape is not None else None,
        "w30":      round(w30, 1),
        "n":        int(len(y_true)),
    }

# =============================================================================
#  PLOTS
# =============================================================================

def plot_scatter(y_true, y_pred_ft, appliance_label, w30_raw,
                 w30_bias, w30_ft, output_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred_ft, alpha=0.5, edgecolors="none",
               color="#9b59b6", s=30, label="Months (eval window)")

    lim = max(float(y_true.max()), float(y_pred_ft.max())) * 1.05
    ax.plot([0, lim], [0, lim],       "k--", linewidth=1, label="Perfect")
    ax.plot([0, lim], [0, lim * 1.3], color="orange", linewidth=0.8,
            linestyle=":", label="±30% band")
    ax.plot([0, lim], [0, lim * 0.7], color="orange", linewidth=0.8,
            linestyle=":")

    ax.set_xlabel("Actual kWh", fontsize=12)
    ax.set_ylabel("Predicted kWh", fontsize=12)
    ax.set_title(
        f"FRIDGE — REFIT Fine-Tuned (outliers excl.)\n"
        f"Raw={w30_raw:.1f}%  Bias={w30_bias:.1f}%  Fine-tuned={w30_ft:.1f}%",
        fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    plt.tight_layout()
    out = output_dir / "refit_ft_fridge_scatter.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [PLOT] {out.name}")


def plot_three_way(house_df, output_dir):
    """Three-bar chart: raw vs bias vs fine-tuned W30% per house."""
    s     = house_df.sort_values("eval_w30_raw", ascending=True)
    x     = np.arange(len(s))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, max(4, len(s) * 0.6)))
    ax.barh(x - width, s["eval_w30_raw"],  width,
            color="#e74c3c", label="Raw (no calib)",   edgecolor="white")
    ax.barh(x,          s["eval_w30_bias"], width,
            color="#e67e22", label="Bias correction",  edgecolor="white")
    ax.barh(x + width,  s["eval_w30_ft"],   width,
            color="#9b59b6", label="Fine-tuned",        edgecolor="white")

    ax.set_yticks(x)
    ax.set_yticklabels(s["house_id"], fontsize=9)
    ax.set_xlabel("W30% (evaluation window)", fontsize=12)
    ax.set_title("FRIDGE — REFIT: Raw vs Bias Correction vs Fine-Tuning",
                 fontsize=12)
    ax.set_xlim(0, 120)
    ax.axvline(70, color="navy",   linestyle="--", linewidth=1, label="70%")
    ax.axvline(50, color="steelblue", linestyle="--", linewidth=1, label="50%")
    ax.legend(fontsize=9, loc="lower right")

    for i, (_, row) in enumerate(s.iterrows()):
        for val, offset in [(row["eval_w30_raw"],  -width),
                            (row["eval_w30_bias"],  0),
                            (row["eval_w30_ft"],    width)]:
            ax.text(val + 0.5, i + offset, f"{val:.0f}%",
                    va="center", fontsize=7.5)

    plt.tight_layout()
    out = output_dir / "refit_ft_fridge_perhouse.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [PLOT] {out.name}")

# =============================================================================
#  MAIN
# =============================================================================

def run_finetune_eval():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  REFIT FRIDGE FINE-TUNING CALIBRATION — VARIANT F")
    print(f"  Fine-tune  : last two layers (Linear 64→32 + Linear 32→1)")
    print(f"  FT window  : months 1–{FT_MONTHS} per house")
    print(f"  Val window : months {FT_MONTHS+1}–{CALIB_MONTHS} per house")
    print(f"  Eval window: months {CALIB_MONTHS+1}–end per house")
    print(f"  Max epochs : {MAX_EPOCHS}  |  Patience: {PATIENCE}  |  LR: {FT_LR}")
    print(f"{'='*70}\n")

    # Load base artifact once
    artifact   = load_model_artifact()
    base_model = artifact["model"]
    scaler     = artifact["scaler"]
    feat_cols  = artifact["feat_cols"]

    # Freeze check on a copy
    _tmp = copy.deepcopy(base_model)
    trainable, total = freeze_except_last_two(_tmp)
    print(f"  Trainable params : {trainable} / {total} "
          f"({trainable/total*100:.1f}%)\n")

    df = load_refit_fridge()

    rows            = []
    all_y_eval      = []
    all_p_raw       = []
    all_p_bias      = []
    all_p_ft        = []

    print(f"\n  {'House':<20} {'FTmo':>4} {'Valmo':>5} {'Evalmo':>6} "
          f"{'BestEp':>7} {'ValW30':>7}"
          f"  {'RawW30':>7}  {'BiasW30':>8}  {'FT W30':>7}  "
          f"{'Δbias':>6}  {'ΔFT':>5}")
    print(f"  {'-'*98}")

    for house, grp in df.groupby("house_id"):
        grp   = grp.sort_values("year_month").reset_index(drop=True)
        total = len(grp)

        n_calib = min(CALIB_MONTHS, total - 1)
        n_ft    = min(FT_MONTHS, n_calib - 1)
        n_val   = n_calib - n_ft
        n_eval  = total - n_calib

        if n_eval < 1 or n_ft < 3:
            print(f"  {house:<20} [SKIP] insufficient months ({total})")
            continue

        ft_df   = grp.iloc[:n_ft].copy()
        val_df  = grp.iloc[n_ft:n_calib].copy()
        eval_df = grp.iloc[n_calib:].copy()

        # house_mean_cons from ft window only (earliest available data)
        house_mean = ft_df["_target"].mean()
        for part in [ft_df, val_df, eval_df]:
            part["house_mean_cons"] = house_mean

        X_ft_raw   = align_features(ft_df,   feat_cols)
        X_val_raw  = align_features(val_df,  feat_cols)
        X_eval_raw = align_features(eval_df, feat_cols)

        y_ft   = ft_df["_target"].values.astype("float32")
        y_val  = val_df["_target"].values.astype("float32")
        y_eval = eval_df["_target"].values.astype("float32")

        # ── Raw predictions ──────────────────────────────────────────────────
        p_eval_raw = predict_raw(base_model, scaler, X_eval_raw)

        # ── Bias correction (from ft window) ─────────────────────────────────
        p_ft_raw_for_bias = predict_raw(base_model, scaler, X_ft_raw)
        bias = float(np.mean(y_ft - p_ft_raw_for_bias))
        p_eval_bias = np.clip(p_eval_raw + bias, 0, None)

        # ── Fine-tuning ───────────────────────────────────────────────────────
        ft_model, best_ep, best_val_w30, _ = fine_tune_house(
            base_model, scaler,
            X_ft_raw, y_ft,
            X_val_raw, y_val,
            house
        )
        ft_model.eval()
        X_eval_scaled = scaler.transform(X_eval_raw)
        with torch.no_grad():
            p_eval_ft = np.clip(
                ft_model(torch.tensor(X_eval_scaled, dtype=torch.float32)
                         ).numpy(), 0, None)

        # ── Metrics ──────────────────────────────────────────────────────────
        m_raw  = compute_metrics(y_eval, p_eval_raw)
        m_bias = compute_metrics(y_eval, p_eval_bias)
        m_ft   = compute_metrics(y_eval, p_eval_ft)

        delta_bias = (m_bias["w30"] or 0) - (m_raw["w30"] or 0)
        delta_ft   = (m_ft["w30"]   or 0) - (m_raw["w30"] or 0)

        print(f"  {house:<20} {n_ft:>4} {n_val:>5} {n_eval:>6} "
              f"{best_ep:>7} {best_val_w30:>6.1f}%"
              f"  {str(m_raw['w30'])+'%':>7}"
              f"  {str(m_bias['w30'])+'%':>8}"
              f"  {str(m_ft['w30'])+'%':>7}"
              f"  {delta_bias:>+5.1f}%"
              f"  {delta_ft:>+4.1f}%")

        rows.append({
            "house_id":        house,
            "ft_months":       n_ft,
            "val_months":      n_val,
            "eval_months":     n_eval,
            "best_epoch":      best_ep,
            "best_val_w30":    best_val_w30,
            "bias":            round(bias, 3),
            "eval_w30_raw":    m_raw["w30"],
            "eval_w30_bias":   m_bias["w30"],
            "eval_w30_ft":     m_ft["w30"],
            "eval_mae_raw":    m_raw["mae"],
            "eval_mae_bias":   m_bias["mae"],
            "eval_mae_ft":     m_ft["mae"],
            "eval_med_mape_raw":  m_raw["med_mape"],
            "eval_med_mape_ft":   m_ft["med_mape"],
            "delta_bias_w30":  round(delta_bias, 1),
            "delta_ft_w30":    round(delta_ft, 1),
        })

        all_y_eval.extend(y_eval.tolist())
        all_p_raw.extend(p_eval_raw.tolist())
        all_p_bias.extend(p_eval_bias.tolist())
        all_p_ft.extend(p_eval_ft.tolist())

    house_df = pd.DataFrame(rows)

    # ── Overall metrics ───────────────────────────────────────────────────────
    y_all  = np.array(all_y_eval)
    ov_raw  = compute_metrics(y_all, np.array(all_p_raw))
    ov_bias = compute_metrics(y_all, np.array(all_p_bias))
    ov_ft   = compute_metrics(y_all, np.array(all_p_ft))

    n_ft_better   = (house_df["delta_ft_w30"] > 0).sum()
    n_ft_same     = (house_df["delta_ft_w30"] == 0).sum()
    n_ft_worse    = (house_df["delta_ft_w30"] < 0).sum()
    n_bias_better = (house_df["delta_bias_w30"] > 0).sum()

    print(f"\n  Overall results (evaluation window):")
    print(f"    Houses : {len(house_df)}")
    print(f"    Fine-tune: {n_ft_better} improved  "
          f"{n_ft_same} unchanged  {n_ft_worse} degraded")
    print(f"    Bias corr: {n_bias_better} improved")
    print(f"")
    print(f"    {'Metric':<12} {'Raw':>10} {'Bias corr':>11} {'Fine-tuned':>12} "
          f"{'ΔBias':>8} {'ΔFT':>8}")
    print(f"    {'-'*62}")

    for name, raw_v, bias_v, ft_v, unit in [
        ("W30%",    ov_raw["w30"],      ov_bias["w30"],
                    ov_ft["w30"],      "%"),
        ("MAE",     ov_raw["mae"],      ov_bias["mae"],
                    ov_ft["mae"],      " kWh"),
        ("MedMAPE", ov_raw["med_mape"], ov_bias["med_mape"],
                    ov_ft["med_mape"], "%"),
        ("RMSE",    ov_raw["rmse"],     ov_bias["rmse"],
                    ov_ft["rmse"],     " kWh"),
    ]:
        if raw_v is not None and ft_v is not None:
            d_bias = (bias_v or 0) - raw_v
            d_ft   = ft_v - raw_v
            print(f"    {name:<12} {str(raw_v)+unit:>10} "
                  f"{str(bias_v)+unit:>11} {str(ft_v)+unit:>12} "
                  f"  {d_bias:>+5.2f}{unit}  {d_ft:>+5.2f}{unit}")

    # ── Save ─────────────────────────────────────────────────────────────────
    house_df.to_csv(OUTPUT_DIR / "refit_ft_fridge_perhouse.csv", index=False)
    pd.DataFrame([{
        "appliance":           "FRIDGE",
        "houses_evaluated":    len(house_df),
        "zero_shot_w30":       ZERO_SHOT_W30,
        "bias_corr_w30_eval":  BIAS_CORR_W30,
        "raw_eval_w30":        ov_raw["w30"],
        "bias_eval_w30":       ov_bias["w30"],
        "ft_eval_w30":         ov_ft["w30"],
        "ft_improved":         int(n_ft_better),
        "ft_degraded":         int(n_ft_worse),
    }]).to_csv(OUTPUT_DIR / "refit_ft_fridge_results.csv", index=False)

    print(f"\n[SAVED] refit_ft_fridge_perhouse.csv")
    print(f"[SAVED] refit_ft_fridge_results.csv")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_scatter(y_all, np.array(all_p_ft), "FRIDGE",
                 ov_raw["w30"], ov_bias["w30"], ov_ft["w30"], OUTPUT_DIR)
    plot_three_way(house_df, OUTPUT_DIR)

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print(f"  FRIDGE REFIT — COMPLETE EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"\n  {'Stage':<35} {'W30%':>8}  {'vs Zero-shot':>13}")
    print(f"  {'-'*60}")
    stages = [
        ("Zero-shot (all months, no calib)",  ZERO_SHOT_W30,       0.0),
        ("Raw (eval window only)",            ov_raw["w30"],
         (ov_raw["w30"] or 0) - ZERO_SHOT_W30),
        ("Bias correction (eval window)",     ov_bias["w30"],
         (ov_bias["w30"] or 0) - ZERO_SHOT_W30),
        ("Fine-tuned last-2 layers (eval)",   ov_ft["w30"],
         (ov_ft["w30"] or 0) - ZERO_SHOT_W30),
    ]
    for label, w30, delta in stages:
        sign = "+" if delta >= 0 else ""
        print(f"  {label:<35} {str(w30)+'%':>8}  {sign}{delta:.1f}%")

    print(f"\n  Note: 'eval window' = months 13–end per house")
    print(f"        'zero-shot'   = all months, raw model, no calibration")
    print(f"\n{'='*70}")
    print(f"  COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_finetune_eval()
