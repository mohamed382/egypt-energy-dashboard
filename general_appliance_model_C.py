"""
=============================================================================
  GENERAL APPLIANCE MODEL — VARIANT C (Best of All)
  --------------------------------------------------
  Per-appliance strategy selected from best results:

    FRIDGE          → MLP [128,64,32]  dropout=0.3  (Base NN — 84.8% W30%)
    WASHING_MACHINE → LightGBM two-stage              (Variant A — 67.7% W30%)
    WATER_HEATER    → LightGBM two-stage, regularized  (fix overfitting)
    AC              → LightGBM                         (Variant A — 51.4% W30%)

  WATER_HEATER fix: cap n_estimators at 200, increase min_child_samples to 10,
  add min_child_weight=10 to prevent memorizing small training set.

  OUTPUT → model_results_C/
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
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

COMBINED_DIR = Path(r"W:\Projects\Grad Project\combined_data")
OUTPUT_DIR   = Path(r"W:\Projects\Grad Project\model_results_C")
MODELS_DIR   = OUTPUT_DIR / "models"

TEST_RATIO   = 0.20
SEED         = 42
MAPE_MIN_KWH = 0.5

MLP_APPLIANCES  = {"FRIDGE"}
LGBM_APPLIANCES = {"WASHING_MACHINE", "WATER_HEATER", "AC"}

TWO_STAGE_APPLIANCES = {"WASHING_MACHINE", "WATER_HEATER"}
TWO_STAGE_THRESH = {
    "WATER_HEATER"   : 0.1,
    "WASHING_MACHINE": 0.5,
}

MIN_HOUSES   = 3
MIN_MONTHS   = 20
MIN_AVG_KWH  = 0.1

# MLP config (FRIDGE only) — Base NN settings that gave 84.8%
HIDDEN_DIMS = [128, 64, 32]
DROPOUT     = 0.3
LR          = 1e-3
EPOCHS      = 200
BATCH_SIZE  = 32
PATIENCE    = 20

# Per-appliance LightGBM config
# WATER_HEATER gets stricter regularization to fix overfitting
LGBM_CONFIG = {
    "AC": {
        "n_estimators_grid": [100, 200, 300, 500],
        "max_depth"        : 5,
        "num_leaves"       : 31,
        "min_child_samples": 5,
        "min_child_weight" : 1e-3,
        "subsample"        : 0.8,
        "colsample_bytree" : 0.8,
        "learning_rate"    : 0.05,
    },
    "WASHING_MACHINE": {
        "n_estimators_grid": [100, 200, 300, 500],
        "max_depth"        : 5,
        "num_leaves"       : 31,
        "min_child_samples": 5,
        "min_child_weight" : 1e-3,
        "subsample"        : 0.8,
        "colsample_bytree" : 0.8,
        "learning_rate"    : 0.05,
    },
    "WATER_HEATER": {
        # Regularized — small dataset (153 active months), was overfitting badly
        "n_estimators_grid": [50, 100, 150, 200],
        "max_depth"        : 4,
        "num_leaves"       : 15,
        "min_child_samples": 10,
        "min_child_weight" : 10.0,
        "subsample"        : 0.7,
        "colsample_bytree" : 0.7,
        "learning_rate"    : 0.05,
        "reg_alpha"        : 0.1,
        "reg_lambda"       : 1.0,
    },
}

DEFAULT_LGBM = LGBM_CONFIG["AC"]

torch.manual_seed(SEED)
np.random.seed(SEED)

# =============================================================================
#  FEATURE COLUMNS
# =============================================================================

NON_FEATURE_COLS = {
    "house_id", "dataset", "appliance", "yearmonth",
    "kwh_total", "active_min_total",
    "is_device_off", "is_vacant",
}

def get_feature_cols(df):
    return [c for c in df.columns
            if c not in NON_FEATURE_COLS
            and pd.api.types.is_numeric_dtype(df[c])]

# =============================================================================
#  MLP (FRIDGE)
# =============================================================================

class ApplianceMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=None, dropout=0.3):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = HIDDEN_DIMS
        layers = []
        in_dim = input_dim
        for i, h in enumerate(hidden_dims):
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head     = nn.Linear(hidden_dims[-1], 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True


def train_mlp(X_train, y_train, input_dim, verbose=True):
    model     = ApplianceMLP(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-5)
    criterion = nn.HuberLoss(delta=1.0)

    n_val   = max(1, int(len(X_train) * 0.15))
    perm    = np.random.permutation(len(X_train))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr = torch.FloatTensor(X_train[tr_idx])
    y_tr = torch.FloatTensor(y_train[tr_idx])
    X_vl = torch.FloatTensor(X_train[val_idx])
    y_vl = torch.FloatTensor(y_train[val_idx])

    loader = DataLoader(TensorDataset(X_tr, y_tr),
                        batch_size=min(BATCH_SIZE, len(X_tr)), shuffle=True)

    best_val, best_state, patience_cnt = np.inf, None, 0

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_vl), y_vl).item()
        scheduler.step(val_loss)

        if val_loss < best_val - 1e-4:
            best_val     = val_loss
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                if verbose:
                    print(f"    Early stop epoch {epoch+1} (val loss {best_val:.4f})")
                break

    if best_state:
        model.load_state_dict(best_state)
    return model


def predict_mlp(model, X):
    model.eval()
    with torch.no_grad():
        preds = model(torch.FloatTensor(X)).numpy()
    return np.clip(preds, 0, None)

# =============================================================================
#  LIGHTGBM (WM, WH, AC)
# =============================================================================

def train_lgbm(X_train, y_train, feature_names, app_col):
    cfg = LGBM_CONFIG.get(app_col, DEFAULT_LGBM)
    best_n, best_mae = 100, np.inf
    tscv = TimeSeriesSplit(n_splits=5)

    for n_est in cfg["n_estimators_grid"]:
        maes = []
        for tr, val in tscv.split(X_train):
            m = lgb.LGBMRegressor(
                n_estimators=n_est,
                max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"],
                num_leaves=cfg["num_leaves"],
                min_child_samples=cfg["min_child_samples"],
                min_child_weight=cfg.get("min_child_weight", 1e-3),
                subsample=cfg["subsample"],
                colsample_bytree=cfg["colsample_bytree"],
                reg_alpha=cfg.get("reg_alpha", 0.0),
                reg_lambda=cfg.get("reg_lambda", 0.0),
                random_state=SEED, verbose=-1,
            )
            m.fit(X_train[tr], y_train[tr])
            preds = np.clip(m.predict(X_train[val]), 0, None)
            maes.append(mean_absolute_error(y_train[val], preds))
        avg = np.mean(maes)
        if avg < best_mae:
            best_mae, best_n = avg, n_est

    print(f"    Best n_estimators={best_n} (CV MAE={best_mae:.3f})")
    model = lgb.LGBMRegressor(
        n_estimators=best_n,
        max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        min_child_weight=cfg.get("min_child_weight", 1e-3),
        subsample=cfg["subsample"],
        colsample_bytree=cfg["colsample_bytree"],
        reg_alpha=cfg.get("reg_alpha", 0.0),
        reg_lambda=cfg.get("reg_lambda", 0.0),
        random_state=SEED, verbose=-1,
    )
    model.fit(X_train, y_train, feature_name=feature_names)
    return model

# =============================================================================
#  TWO-STAGE MODEL
# =============================================================================

def train_two_stage_lgbm(X_train, y_train_kwh, app_col, feature_names):
    thresh   = TWO_STAGE_THRESH.get(app_col, 0.5)
    print(f"  Two-stage threshold: {thresh} kWh")
    y_binary = (y_train_kwh > thresh).astype(int)
    clf      = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(X_train, y_binary)
    print(f"  Classifier: {y_binary.sum()}/{len(y_binary)} active months")
    active = y_train_kwh > thresh
    print(f"  Training LightGBM regressor on {active.sum()} active months...")
    reg = train_lgbm(X_train[active], y_train_kwh[active], feature_names, app_col)
    return clf, reg


def train_two_stage_mlp(X_train, y_train_kwh, app_col):
    thresh   = TWO_STAGE_THRESH.get(app_col, 0.5)
    print(f"  Two-stage threshold: {thresh} kWh")
    y_binary = (y_train_kwh > thresh).astype(int)
    clf      = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(X_train, y_binary)
    print(f"  Classifier: {y_binary.sum()}/{len(y_binary)} active months")
    active = y_train_kwh > thresh
    print(f"  Training MLP regressor on {active.sum()} active months...")
    reg = train_mlp(X_train[active], y_train_kwh[active], input_dim=X_train.shape[1])
    return clf, reg


def predict_two_stage(clf, reg, X, use_mlp=False):
    prob  = clf.predict_proba(X)[:, 1]
    preds = predict_mlp(reg, X) if use_mlp else np.clip(reg.predict(X), 0, None)
    preds[prob < 0.5] = 0.0
    return preds

# =============================================================================
#  LOAD & SPLIT
# =============================================================================

def load_and_split(app_col):
    path = COMBINED_DIR / f"combined_{app_col}_all.csv"
    if not path.exists():
        print(f"  [SKIP] {path.name} not found")
        return None, None, None

    df = pd.read_csv(path)
    df["yearmonth"] = df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))
    df = df.sort_values(["house_id", "yearmonth"]).reset_index(drop=True)
    df = df.dropna(subset=["kwh_total"])

    house_avg    = df.groupby("house_id")["kwh_total"].mean()
    valid_houses = house_avg[house_avg >= MIN_AVG_KWH].index
    removed      = set(df["house_id"].unique()) - set(valid_houses)
    if removed:
        print(f"  Removed ghost houses: {sorted(removed)}")
    df = df[df["house_id"].isin(valid_houses)].copy()

    if df["house_id"].nunique() < MIN_HOUSES or len(df) < MIN_MONTHS:
        print(f"  [SKIP] Below minimum threshold")
        return None, None, None

    global_avg = df["kwh_total"].mean()
    house_int  = df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6)
    df["house_usage_intensity"] = df["house_id"].map(house_int)

    np.random.seed(SEED)
    test_idx = []
    for house_id, group in df.groupby("house_id"):
        n_test  = max(1, int(len(group) * TEST_RATIO))
        sampled = group.sample(n=n_test, random_state=SEED).index.tolist()
        test_idx.extend(sampled)

    test_df  = df.loc[test_idx].copy().reset_index(drop=True)
    train_df = df.drop(index=test_idx).copy().reset_index(drop=True)
    train_df = train_df[train_df["is_vacant"] == 0].copy()
    feat_cols = get_feature_cols(df)

    if "dataset" in df.columns:
        print(f"  Datasets: {sorted(df['dataset'].unique())}")
    print(f"  Houses: {df['house_id'].nunique()} | Months: {len(df)} | Features: {len(feat_cols)}")
    print(f"  Train: {len(train_df)} | Test: {len(test_df)}")
    return train_df, test_df, feat_cols

# =============================================================================
#  PREPARE X, y
# =============================================================================

def prepare_Xy(df, feat_cols, scaler=None, medians=None,
               house_means=None, fit=False):
    X        = df[feat_cols].copy()
    lag_cols = [c for c in feat_cols
                if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]

    if fit:
        house_means = {}
        if "house_id" in df.columns:
            house_means = df.groupby("house_id")["kwh_total"].mean().to_dict()
        for col in lag_cols:
            for hid, hmean in house_means.items():
                mask = (df["house_id"] == hid) & X[col].isna()
                X.loc[mask, col] = hmean
        medians  = X.median()
        X        = X.fillna(medians)
        scaler   = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        if house_means and "house_id" in df.columns:
            for col in lag_cols:
                for hid, hmean in house_means.items():
                    mask = (df["house_id"] == hid) & X[col].isna()
                    X.loc[mask, col] = hmean
        X        = X.fillna(medians)
        X_scaled = scaler.transform(X)

    y_kwh  = df["kwh_total"].values.astype(float)
    y_amin = df["active_min_total"].values.astype(float)
    return X_scaled, y_kwh, y_amin, scaler, medians, house_means

# =============================================================================
#  METRICS & PLOTS
# =============================================================================

def compute_metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true >= MAPE_MIN_KWH
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]) * 100) \
           if mask.sum() > 0 else np.nan
    print(f"  {label:25s}  MAE={mae:.3f}  RMSE={rmse:.3f}  MeanMAPE={mape:.1f}%")
    return mae, rmse, mape


def plot_actual_vs_predicted(test_df, y_true, y_pred, app_col, mae, mape, output_dir):
    fig, ax  = plt.subplots(figsize=(10, 6))
    datasets = sorted(test_df["dataset"].unique()) if "dataset" in test_df.columns \
               else ["ALL"]
    colors   = plt.cm.tab10(np.linspace(0, 1, max(len(datasets), 1)))
    cmap     = dict(zip(datasets, colors))
    for ds in datasets:
        mask = (test_df["dataset"] == ds).values if "dataset" in test_df.columns \
               else np.ones(len(test_df), dtype=bool)
        ax.scatter(y_true[mask], y_pred[mask], alpha=0.6, s=40,
                   label=ds, color=cmap.get(ds, "steelblue"))
    lim = max(y_true.max(), y_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect")
    ax.set_xlabel("Actual kWh")
    ax.set_ylabel("Predicted kWh")
    ax.set_title(f"{app_col} — Actual vs Predicted\n"
                 f"MAE={mae:.3f} kWh | MeanMAPE={mape:.1f}%")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = output_dir / f"plot_{app_col}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Plot → {out.name}")

# =============================================================================
#  MAIN
# =============================================================================

def run_model():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    combined_files = sorted(COMBINED_DIR.glob("combined_*_all.csv"))
    if not combined_files:
        print(f"[ERROR] No files in {COMBINED_DIR}. Run combine_all.py first.")
        return

    appliance_cols = [f.stem.replace("combined_", "").replace("_all", "")
                      for f in combined_files]

    print(f"\n{'='*70}")
    print(f"  VARIANT C — Best of All")
    print(f"  FRIDGE:          MLP {HIDDEN_DIMS} dropout={DROPOUT}")
    print(f"  WASHING_MACHINE: LightGBM two-stage (standard)")
    print(f"  WATER_HEATER:    LightGBM two-stage (regularized)")
    print(f"  AC:              LightGBM")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}")

    all_results = []

    for app_col in appliance_cols:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {app_col}")
        print(f"{'='*70}")

        train_df, test_df, feat_cols = load_and_split(app_col)
        if train_df is None or len(train_df) < 5:
            print(f"  [SKIP] Not enough data")
            continue

        X_train, y_train_kwh, y_train_amin, scaler, medians, house_means = \
            prepare_Xy(train_df, feat_cols, fit=True)
        X_test, y_test_kwh, y_test_amin, _, _, _ = \
            prepare_Xy(test_df, feat_cols, scaler=scaler,
                       medians=medians, house_means=house_means, fit=False)

        use_mlp      = app_col in MLP_APPLIANCES
        is_two_stage = app_col in TWO_STAGE_APPLIANCES

        if use_mlp:
            print(f"\n  Training MLP {HIDDEN_DIMS} ({X_train.shape[1]} features)...")
            main_model  = train_mlp(X_train, y_train_kwh, input_dim=X_train.shape[1])
            train_preds = predict_mlp(main_model, X_train)
            test_preds  = predict_mlp(main_model, X_test)
            clf = reg = None
        elif is_two_stage:
            print(f"\n  Training TWO-STAGE (Logistic + LightGBM)...")
            clf, reg    = train_two_stage_lgbm(X_train, y_train_kwh, app_col, feat_cols)
            train_preds = predict_two_stage(clf, reg, X_train)
            test_preds  = predict_two_stage(clf, reg, X_test)
            main_model  = reg
        else:
            print(f"\n  Training LightGBM ({X_train.shape[1]} features)...")
            main_model  = train_lgbm(X_train, y_train_kwh, feat_cols, app_col)
            train_preds = np.clip(main_model.predict(X_train), 0, None)
            test_preds  = np.clip(main_model.predict(X_test),  0, None)
            clf = None

        print(f"\n  Train:")
        compute_metrics(y_train_kwh, train_preds, "kWh")
        print(f"\n  Test:")
        mae, rmse, mape = compute_metrics(y_test_kwh, test_preds, "kWh")

        mask = y_test_kwh >= MAPE_MIN_KWH
        if mask.sum() > 0:
            mape_vals = np.abs((y_test_kwh[mask] - test_preds[mask])
                               / y_test_kwh[mask]) * 100
            within30  = (mape_vals <= 30).mean() * 100
            med_mape  = float(np.median(mape_vals))
            print(f"  W20%={(mape_vals<=20).mean()*100:.1f}%  "
                  f"W30%={within30:.1f}%  "
                  f"W50%={(mape_vals<=50).mean()*100:.1f}%  "
                  f"MedMAPE={med_mape:.1f}%")
        else:
            mape_vals = np.array([np.nan])
            med_mape  = np.nan
            within30  = 0.0

        if "dataset" in test_df.columns:
            print(f"\n  Per-dataset breakdown:")
            for ds in sorted(test_df["dataset"].unique()):
                dmask = (test_df["dataset"] == ds).values & mask
                if dmask.sum() > 0:
                    dm = np.abs((y_test_kwh[dmask] - test_preds[dmask])
                                / y_test_kwh[dmask]) * 100
                    print(f"    {ds:<12}  n={dmask.sum():>3}  "
                          f"MedMAPE={np.median(dm):.1f}%  "
                          f"W30%={(dm<=30).mean()*100:.1f}%")

        row_mape  = np.where(y_test_kwh >= MAPE_MIN_KWH,
                             np.abs((y_test_kwh - test_preds) / y_test_kwh) * 100,
                             np.nan)
        id_cols   = [c for c in ["house_id", "dataset", "yearmonth", "is_vacant"]
                     if c in test_df.columns]
        result_df = test_df[id_cols].copy()
        result_df["appliance"]         = app_col
        result_df["yearmonth"]         = result_df["yearmonth"].astype(str)
        result_df["actual_kwh"]        = y_test_kwh
        result_df["predicted_kwh"]     = test_preds.round(4)
        result_df["actual_active_min"] = y_test_amin
        result_df["mape_pct"]          = np.round(row_mape, 1)

        pred_path = OUTPUT_DIR / f"predictions_{app_col}.csv"
        result_df.to_csv(pred_path, index=False)
        print(f"\n  Predictions → {pred_path.name}")

        plot_actual_vs_predicted(test_df, y_test_kwh, test_preds,
                                  app_col, mae, mape, OUTPUT_DIR)

        bundle = {
            "app_col"    : app_col,
            "feat_cols"  : feat_cols,
            "scaler"     : scaler,
            "medians"    : medians,
            "house_means": house_means,
            "is_two_stage": is_two_stage,
            "use_mlp"    : use_mlp,
            "input_dim"  : X_train.shape[1],
            "hidden_dims": HIDDEN_DIMS,
            "dropout"    : DROPOUT,
        }
        if is_two_stage:
            bundle["classifier"] = clf
            bundle["regressor"]  = reg
        else:
            bundle["model"] = main_model

        with open(MODELS_DIR / f"model_{app_col}.pkl", "wb") as f:
            pickle.dump(bundle, f)
        print(f"  Model → models/model_{app_col}.pkl")

        algo = "MLP" if use_mlp else \
               ("LGBM-2stage-reg" if app_col == "WATER_HEATER" else
                "LGBM-2stage" if is_two_stage else "LGBM")

        all_results.append({
            "appliance"      : app_col,
            "algorithm"      : algo,
            "n_train"        : len(train_df),
            "n_test"         : len(test_df),
            "mae_kwh"        : round(mae, 4),
            "rmse_kwh"       : round(rmse, 4),
            "mean_mape_pct"  : round(float(mape), 1),
            "median_mape_pct": round(med_mape, 1),
            "within_30_pct"  : round(within30, 1),
        })

    if all_results:
        pd.DataFrame(all_results).to_csv(OUTPUT_DIR / "model_summary.csv", index=False)
        print(f"\n\n{'='*70}")
        print(f"  SUMMARY — VARIANT C")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<20} {'Algo':<18} {'Train':>6} {'Test':>6} "
              f"{'MAE':>8} {'MedMAPE':>9} {'W30%':>7}")
        print(f"  {'-'*76}")
        for r in all_results:
            print(f"  {r['appliance']:<20} {r['algorithm']:<18} "
                  f"{r['n_train']:>6} {r['n_test']:>6} "
                  f"{r['mae_kwh']:>8.3f} {r['median_mape_pct']:>8.1f}% "
                  f"{r['within_30_pct']:>6.1f}%")

    print(f"\n{'='*70}\n  TRAINING COMPLETE — VARIANT C\n{'='*70}\n")


if __name__ == "__main__":
    run_model()
