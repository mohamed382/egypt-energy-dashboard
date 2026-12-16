"""
=============================================================================
  GENERAL APPLIANCE MODEL — VARIANT E (Partial REFIT in Training)
  ---------------------------------------------------------------
  Extends Variant D by adding a random subset of REFIT houses to training.

  REFIT split (fixed seed=42 for reproducibility):
    30% of REFIT houses → added to training set
    70% of REFIT houses → held out as test set (same as before)

  This is domain adaptation: the model sees some UK household patterns
  during training, improving generalization to unseen UK houses.

  Per appliance datasets:
    FRIDGE          → DEDDIAG + UKDALE + REFIT_train
    WASHING_MACHINE → DEDDIAG + REFIT_train
    WATER_HEATER    → PLEGMA  (no REFIT water heater data)
    AC              → PLEGMA  (no REFIT AC data)

  OUTPUT → model_results_E/
           refit_results_E/  (test results on held-out REFIT houses)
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
REFIT_DIR    = Path(r"W:\Projects\Grad Project\refit_preprocessed")
OUTPUT_DIR   = Path(r"W:\Projects\Grad Project\model_results_E")
MODELS_DIR   = OUTPUT_DIR / "models"
REFIT_OUT    = Path(r"W:\Projects\Grad Project\refit_results_E")

TEST_RATIO      = 0.20
REFIT_TRAIN_RATIO = 0.30   # 30% of REFIT houses go to training
SEED            = 42
MAPE_MIN_KWH    = 0.5
MIN_HOUSES      = 3
MIN_MONTHS      = 20
MIN_AVG_KWH     = 0.1

DATASET_SUBSETS = {
    "FRIDGE"         : ["DEDDIAG", "UKDALE"],
    "WASHING_MACHINE": ["DEDDIAG"],
    "WATER_HEATER"   : ["PLEGMA"],
    "AC"             : ["PLEGMA"],
}

# REFIT appliance file mapping
REFIT_APPLIANCES = {"FRIDGE", "WASHING_MACHINE"}

MLP_APPLIANCES       = {"FRIDGE"}
TWO_STAGE_APPLIANCES = {"WASHING_MACHINE", "WATER_HEATER"}
TWO_STAGE_THRESH     = {"WATER_HEATER": 0.1, "WASHING_MACHINE": 0.5}

HIDDEN_DIMS = [128, 64, 32]
DROPOUT     = 0.3
LR          = 1e-3
EPOCHS      = 200
BATCH_SIZE  = 32
PATIENCE    = 20

LGBM_CONFIG = {
    "AC": dict(n_estimators_grid=[100,200,300,500], max_depth=5, num_leaves=31,
               min_child_samples=5, min_child_weight=1e-3,
               subsample=0.8, colsample_bytree=0.8, learning_rate=0.05,
               reg_alpha=0.0, reg_lambda=0.0),
    "WASHING_MACHINE": dict(n_estimators_grid=[100,200,300,500], max_depth=5, num_leaves=31,
               min_child_samples=5, min_child_weight=1e-3,
               subsample=0.8, colsample_bytree=0.8, learning_rate=0.05,
               reg_alpha=0.0, reg_lambda=0.0),
    "WATER_HEATER": dict(n_estimators_grid=[50,100,150,200], max_depth=4, num_leaves=15,
               min_child_samples=10, min_child_weight=10.0,
               subsample=0.7, colsample_bytree=0.7, learning_rate=0.05,
               reg_alpha=0.1, reg_lambda=1.0),
}

NON_FEATURE_COLS = {
    "house_id", "dataset", "appliance", "yearmonth",
    "kwh_total", "active_min_total", "is_device_off", "is_vacant",
}

torch.manual_seed(SEED)
np.random.seed(SEED)

# =============================================================================
#  MLP
# =============================================================================

class ApplianceMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=None, dropout=0.3):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = HIDDEN_DIMS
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


def train_mlp(X, y, input_dim, verbose=True):
    model     = ApplianceMLP(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-5)
    criterion = nn.HuberLoss(delta=1.0)
    n_val     = max(1, int(len(X) * 0.15))
    perm      = np.random.permutation(len(X))
    vi, ti    = perm[:n_val], perm[n_val:]
    Xtr, ytr  = torch.FloatTensor(X[ti]), torch.FloatTensor(y[ti])
    Xvl, yvl  = torch.FloatTensor(X[vi]), torch.FloatTensor(y[vi])
    loader    = DataLoader(TensorDataset(Xtr, ytr),
                           batch_size=min(BATCH_SIZE, len(Xtr)), shuffle=True)
    best_val, best_state, pat = np.inf, None, 0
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
            vl = criterion(model(Xvl), yvl).item()
        scheduler.step(vl)
        if vl < best_val - 1e-4:
            best_val, best_state, pat = vl, {k: v.clone() for k,v in model.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= PATIENCE:
                if verbose: print(f"    Early stop epoch {epoch+1} (val loss {best_val:.4f})")
                break
    if best_state: model.load_state_dict(best_state)
    return model


def predict_mlp(model, X):
    model.eval()
    with torch.no_grad():
        return np.clip(model(torch.FloatTensor(X)).numpy(), 0, None)

# =============================================================================
#  LIGHTGBM
# =============================================================================

def train_lgbm(X, y, feat_names, app_col):
    cfg = LGBM_CONFIG.get(app_col, LGBM_CONFIG["AC"])
    best_n, best_mae = 100, np.inf
    tscv = TimeSeriesSplit(n_splits=5)
    for n in cfg["n_estimators_grid"]:
        maes = []
        for tr, val in tscv.split(X):
            m = lgb.LGBMRegressor(
                n_estimators=n, max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"],
                min_child_samples=cfg["min_child_samples"],
                min_child_weight=cfg.get("min_child_weight", 1e-3),
                subsample=cfg["subsample"], colsample_bytree=cfg["colsample_bytree"],
                reg_alpha=cfg.get("reg_alpha", 0), reg_lambda=cfg.get("reg_lambda", 0),
                random_state=SEED, verbose=-1)
            m.fit(X[tr], y[tr])
            maes.append(mean_absolute_error(y[val], np.clip(m.predict(X[val]), 0, None)))
        if maes and np.mean(maes) < best_mae:
            best_mae, best_n = np.mean(maes), n
    print(f"    Best n_estimators={best_n} (CV MAE={best_mae:.3f})")
    model = lgb.LGBMRegressor(
        n_estimators=best_n, max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        min_child_weight=cfg.get("min_child_weight", 1e-3),
        subsample=cfg["subsample"], colsample_bytree=cfg["colsample_bytree"],
        reg_alpha=cfg.get("reg_alpha", 0), reg_lambda=cfg.get("reg_lambda", 0),
        random_state=SEED, verbose=-1)
    model.fit(X, y, feature_name=feat_names)
    return model


def train_two_stage(X, y_kwh, app_col, feat_names):
    thresh = TWO_STAGE_THRESH[app_col]
    print(f"  Two-stage threshold: {thresh} kWh")
    y_bin  = (y_kwh > thresh).astype(int)
    clf    = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(X, y_bin)
    print(f"  Classifier: {y_bin.sum()}/{len(y_bin)} active months")
    active = y_kwh > thresh
    print(f"  Training LightGBM on {active.sum()} active months...")
    reg    = train_lgbm(X[active], y_kwh[active], feat_names, app_col)
    return clf, reg


def predict_two_stage(clf, reg, X):
    prob  = clf.predict_proba(X)[:, 1]
    preds = np.clip(reg.predict(X), 0, None)
    preds[prob < 0.5] = 0.0
    return preds

# =============================================================================
#  LOAD REFIT DATA AND SPLIT INTO TRAIN/TEST HOUSES
# =============================================================================

def load_refit_split(app_col):
    """
    Load REFIT data and split houses into train/test sets.
    Returns (refit_train_df, refit_test_df) or (None, None).
    """
    if app_col not in REFIT_APPLIANCES:
        return None, None

    candidates = [
        REFIT_DIR / f"combined_{app_col}_refit.csv",
        REFIT_DIR / f"combined_{app_col}.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None, None

    df = pd.read_csv(path)
    df["yearmonth"] = df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))
    df = df.sort_values(["house_id", "yearmonth"]).reset_index(drop=True)
    df = df.dropna(subset=["kwh_total"])
    df["dataset"] = "REFIT"

    # Random split of houses
    all_houses = sorted(df["house_id"].unique())
    np.random.seed(SEED)
    np.random.shuffle(all_houses)
    n_train = max(1, int(len(all_houses) * REFIT_TRAIN_RATIO))
    train_houses = all_houses[:n_train]
    test_houses  = all_houses[n_train:]

    print(f"  REFIT split: {len(train_houses)} train houses, "
          f"{len(test_houses)} test houses")
    print(f"    Train: {sorted(train_houses)}")
    print(f"    Test:  {sorted(test_houses)}")

    refit_train = df[df["house_id"].isin(train_houses)].copy()
    refit_test  = df[df["house_id"].isin(test_houses)].copy()

    return refit_train, refit_test

# =============================================================================
#  LOAD & SPLIT (with REFIT train houses added)
# =============================================================================

def load_and_split(app_col, refit_train_df=None):
    path = COMBINED_DIR / f"combined_{app_col}_all.csv"
    if not path.exists():
        print(f"  [SKIP] {path.name} not found")
        return None, None, None

    df = pd.read_csv(path)
    df["yearmonth"] = df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))

    # Filter to ablation-optimal datasets
    allowed = DATASET_SUBSETS.get(app_col, None)
    if allowed and "dataset" in df.columns:
        df = df[df["dataset"].isin(allowed)].copy()

    # Add REFIT training houses if available
    if refit_train_df is not None and len(refit_train_df) > 0:
        # Align columns
        all_cols = list(set(df.columns) | set(refit_train_df.columns))
        for col in all_cols:
            if col not in df.columns:
                df[col] = np.nan
            if col not in refit_train_df.columns:
                refit_train_df[col] = np.nan
        df = pd.concat([df, refit_train_df[df.columns]], ignore_index=True)
        print(f"  Added {len(refit_train_df)} REFIT training rows")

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
    df["house_usage_intensity"] = df["house_id"].map(
        df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6))

    np.random.seed(SEED)
    test_idx = []
    for hid, grp in df.groupby("house_id"):
        test_idx.extend(grp.sample(n=max(1, int(len(grp)*TEST_RATIO)),
                                    random_state=SEED).index.tolist())
    test_df  = df.loc[test_idx].copy().reset_index(drop=True)
    train_df = df.drop(index=test_idx).copy().reset_index(drop=True)
    train_df = train_df[train_df["is_vacant"] == 0].copy()
    feat_cols = [c for c in df.columns if c not in NON_FEATURE_COLS
                 and pd.api.types.is_numeric_dtype(df[c])]

    if "dataset" in df.columns:
        print(f"  Datasets: {sorted(df['dataset'].unique())}")
    print(f"  Houses: {df['house_id'].nunique()} | Months: {len(df)} | Features: {len(feat_cols)}")
    print(f"  Train: {len(train_df)} | Test: {len(test_df)}")
    return train_df, test_df, feat_cols

# =============================================================================
#  PREPARE X, y
# =============================================================================

def prepare_Xy(df, feat_cols, scaler=None, medians=None, house_means=None, fit=False):
    X        = df[feat_cols].copy()
    lag_cols = [c for c in feat_cols if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]
    if fit:
        house_means = df.groupby("house_id")["kwh_total"].mean().to_dict() \
                      if "house_id" in df.columns else {}
    for col in lag_cols:
        for hid, hm in (house_means or {}).items():
            mask = (df["house_id"] == hid) & X[col].isna()
            X.loc[mask, col] = hm
    if fit:
        medians = X.median(); X = X.fillna(medians)
        scaler  = StandardScaler(); X_scaled = scaler.fit_transform(X)
    else:
        X = X.fillna(medians); X_scaled = scaler.transform(X)
    return X_scaled, df["kwh_total"].values.astype(float), \
           df["active_min_total"].values.astype(float), scaler, medians, house_means

# =============================================================================
#  METRICS & PLOTS
# =============================================================================

def compute_metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true >= MAPE_MIN_KWH
    mape = np.mean(np.abs((y_true[mask]-y_pred[mask])/y_true[mask])*100) \
           if mask.sum() > 0 else np.nan
    print(f"  {label:25s}  MAE={mae:.3f}  RMSE={rmse:.3f}  MeanMAPE={mape:.1f}%")
    return mae, rmse, mape


def plot_actual_vs_predicted(test_df, y_true, y_pred, app_col, mae, mape, output_dir):
    fig, ax  = plt.subplots(figsize=(10, 6))
    datasets = sorted(test_df["dataset"].unique()) if "dataset" in test_df.columns else ["ALL"]
    colors   = plt.cm.tab10(np.linspace(0, 1, max(len(datasets), 1)))
    cmap     = dict(zip(datasets, colors))
    for ds in datasets:
        mask = (test_df["dataset"] == ds).values if "dataset" in test_df.columns \
               else np.ones(len(test_df), dtype=bool)
        ax.scatter(y_true[mask], y_pred[mask], alpha=0.6, s=40,
                   label=ds, color=cmap.get(ds, "steelblue"))
    lim = max(y_true.max(), y_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect")
    ax.set_xlabel("Actual kWh"); ax.set_ylabel("Predicted kWh")
    ax.set_title(f"{app_col} — Actual vs Predicted\nMAE={mae:.3f} kWh | MeanMAPE={mape:.1f}%")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout()
    out = output_dir / f"plot_{app_col}.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"  Plot → {out.name}")

# =============================================================================
#  EVALUATE ON HELD-OUT REFIT TEST HOUSES
# =============================================================================

def evaluate_refit_test(app_col, refit_test_df, bundle):
    """Evaluate model on held-out REFIT test houses."""
    if refit_test_df is None or len(refit_test_df) == 0:
        return

    feat_cols   = bundle["feat_cols"]
    scaler      = bundle["scaler"]
    medians     = bundle["medians"]
    house_means = bundle.get("house_means", {})

    df = refit_test_df.copy()
    for col in feat_cols:
        if col not in df.columns:
            df[col] = np.nan

    X = df[feat_cols].copy()
    lag_cols = [c for c in feat_cols if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]
    refit_hm = df.groupby("house_id")["kwh_total"].mean().to_dict()
    for col in lag_cols:
        for hid, hm in refit_hm.items():
            mask = (df["house_id"] == hid) & X[col].isna()
            X.loc[mask, col] = hm
    X = X.fillna(medians)
    X_scaled = scaler.transform(X)
    y_true   = df["kwh_total"].values.astype(float)

    use_mlp      = bundle.get("use_mlp", False)
    is_two_stage = bundle["is_two_stage"]

    if use_mlp:
        preds = predict_mlp(bundle["model"], X_scaled)
    elif is_two_stage:
        clf   = bundle["classifier"]
        reg   = bundle["regressor"]
        prob  = clf.predict_proba(X_scaled)[:, 1]
        preds = np.clip(reg.predict(X_scaled), 0, None)
        preds[prob < 0.5] = 0.0
    else:
        preds = np.clip(bundle["model"].predict(X_scaled), 0, None)

    mask = y_true >= MAPE_MIN_KWH
    if mask.sum() == 0:
        return

    mape_vals = np.abs((y_true[mask] - preds[mask]) / y_true[mask]) * 100
    w30       = (mape_vals <= 30).mean() * 100
    med_mape  = float(np.median(mape_vals))
    mae_val   = mean_absolute_error(y_true, preds)

    print(f"\n  REFIT TEST (held-out houses):")
    print(f"  Houses: {sorted(df['house_id'].unique())}")
    print(f"  MAE={mae_val:.3f}  MedMAPE={med_mape:.1f}%  W30%={w30:.1f}%  n={mask.sum()}")

    # Per-house breakdown
    print(f"\n  {'House':<22} {'Months':>7} {'W30%':>7} {'MedMAPE':>9}")
    print(f"  {'-'*48}")
    for hid in sorted(df["house_id"].unique()):
        hmask = (df["house_id"] == hid).values & mask
        if hmask.sum() == 0: continue
        hm = np.abs((y_true[hmask]-preds[hmask])/y_true[hmask])*100
        print(f"  {hid:<22} {hmask.sum():>7} {(hm<=30).mean()*100:>6.1f}% "
              f"{np.median(hm):>8.1f}%")

    # Save predictions
    REFIT_OUT.mkdir(parents=True, exist_ok=True)
    row_mape = np.where(y_true >= MAPE_MIN_KWH,
                        np.abs((y_true-preds)/y_true)*100, np.nan)
    out_df = df[["house_id","yearmonth"]].copy()
    out_df["yearmonth"]     = out_df["yearmonth"].astype(str)
    out_df["appliance"]     = app_col
    out_df["actual_kwh"]    = y_true
    out_df["predicted_kwh"] = preds.round(4)
    out_df["mape_pct"]      = np.round(row_mape, 1)
    out_df.to_csv(REFIT_OUT / f"refit_test_{app_col}.csv", index=False)

    return {"appliance": app_col, "w30": round(w30,1),
            "med_mape": round(med_mape,1), "mae": round(mae_val,4),
            "n_houses": df["house_id"].nunique(), "n_months": int(mask.sum())}

# =============================================================================
#  MAIN
# =============================================================================

def run_model():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REFIT_OUT.mkdir(parents=True, exist_ok=True)

    combined_files = sorted(COMBINED_DIR.glob("combined_*_all.csv"))
    if not combined_files:
        print(f"[ERROR] No files in {COMBINED_DIR}.")
        return

    appliance_cols = [f.stem.replace("combined_","").replace("_all","")
                      for f in combined_files]

    print(f"\n{'='*70}")
    print(f"  VARIANT E — Partial REFIT in Training ({int(REFIT_TRAIN_RATIO*100)}% REFIT houses)")
    for app, ds in DATASET_SUBSETS.items():
        refit_note = " + REFIT_train" if app in REFIT_APPLIANCES else ""
        print(f"  {app:<20}: {ds}{refit_note}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}")

    all_results  = []
    refit_results = []

    for app_col in appliance_cols:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {app_col}")
        print(f"{'='*70}")

        # Load REFIT split
        refit_train_df, refit_test_df = load_refit_split(app_col)

        train_df, test_df, feat_cols = load_and_split(app_col, refit_train_df)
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
            main_model  = train_mlp(X_train, y_train_kwh, X_train.shape[1])
            train_preds = predict_mlp(main_model, X_train)
            test_preds  = predict_mlp(main_model, X_test)
            clf = reg = None
        elif is_two_stage:
            print(f"\n  Training TWO-STAGE (Logistic + LightGBM)...")
            clf, reg    = train_two_stage(X_train, y_train_kwh, app_col, feat_cols)
            train_preds = predict_two_stage(clf, reg, X_train)
            test_preds  = predict_two_stage(clf, reg, X_test)
            main_model  = reg
        else:
            print(f"\n  Training LightGBM ({X_train.shape[1]} features)...")
            main_model  = train_lgbm(X_train, y_train_kwh, feat_cols, app_col)
            train_preds = np.clip(main_model.predict(X_train), 0, None)
            test_preds  = np.clip(main_model.predict(X_test),  0, None)
            clf = None

        print(f"\n  Train:"); compute_metrics(y_train_kwh, train_preds, "kWh")
        print(f"\n  Internal test:"); mae, rmse, mape = compute_metrics(y_test_kwh, test_preds, "kWh")

        mask = y_test_kwh >= MAPE_MIN_KWH
        if mask.sum() > 0:
            mape_vals = np.abs((y_test_kwh[mask]-test_preds[mask])/y_test_kwh[mask])*100
            within30  = (mape_vals <= 30).mean() * 100
            med_mape  = float(np.median(mape_vals))
            print(f"  W30%={within30:.1f}%  MedMAPE={med_mape:.1f}%")
        else:
            mape_vals = np.array([np.nan]); med_mape = np.nan; within30 = 0.0

        if "dataset" in test_df.columns:
            print(f"\n  Per-dataset breakdown:")
            for ds in sorted(test_df["dataset"].unique()):
                dmask = (test_df["dataset"] == ds).values & mask
                if dmask.sum() > 0:
                    dm = np.abs((y_test_kwh[dmask]-test_preds[dmask])/y_test_kwh[dmask])*100
                    print(f"    {ds:<12}  n={dmask.sum():>3}  "
                          f"MedMAPE={np.median(dm):.1f}%  W30%={(dm<=30).mean()*100:.1f}%")

        # Save bundle
        bundle = {
            "app_col": app_col, "feat_cols": feat_cols, "scaler": scaler,
            "medians": medians, "house_means": house_means,
            "is_two_stage": is_two_stage, "use_mlp": use_mlp,
            "input_dim": X_train.shape[1], "hidden_dims": HIDDEN_DIMS, "dropout": DROPOUT,
        }
        if is_two_stage:
            bundle["classifier"] = clf; bundle["regressor"] = reg
        else:
            bundle["model"] = main_model

        with open(MODELS_DIR / f"model_{app_col}.pkl", "wb") as f:
            pickle.dump(bundle, f)

        # Evaluate on held-out REFIT test houses
        r = evaluate_refit_test(app_col, refit_test_df, bundle)
        if r: refit_results.append(r)

        # Plots & predictions
        row_mape = np.where(y_test_kwh >= MAPE_MIN_KWH,
                            np.abs((y_test_kwh-test_preds)/y_test_kwh)*100, np.nan)
        id_cols  = [c for c in ["house_id","dataset","yearmonth","is_vacant"] if c in test_df.columns]
        res_df   = test_df[id_cols].copy()
        res_df["appliance"]     = app_col
        res_df["yearmonth"]     = res_df["yearmonth"].astype(str)
        res_df["actual_kwh"]    = y_test_kwh
        res_df["predicted_kwh"] = test_preds.round(4)
        res_df["mape_pct"]      = np.round(row_mape, 1)
        res_df.to_csv(OUTPUT_DIR / f"predictions_{app_col}.csv", index=False)
        print(f"\n  Predictions → predictions_{app_col}.csv")
        plot_actual_vs_predicted(test_df, y_test_kwh, test_preds, app_col, mae, mape, OUTPUT_DIR)
        print(f"  Model → models/model_{app_col}.pkl")

        algo = "MLP" if use_mlp else \
               ("LGBM-2stage-reg" if app_col=="WATER_HEATER" else
                "LGBM-2stage" if is_two_stage else "LGBM")
        all_results.append({
            "appliance": app_col, "algorithm": algo,
            "datasets": "+".join(DATASET_SUBSETS.get(app_col,["ALL"])) +
                        ("+REFIT_train" if app_col in REFIT_APPLIANCES else ""),
            "n_train": len(train_df), "n_test": len(test_df),
            "mae_kwh": round(mae,4), "median_mape_pct": round(med_mape,1),
            "within_30_pct": round(within30,1),
        })

    if all_results:
        pd.DataFrame(all_results).to_csv(OUTPUT_DIR/"model_summary.csv", index=False)
        print(f"\n\n{'='*70}")
        print(f"  SUMMARY — VARIANT E (Internal Test)")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<20} {'Datasets':<30} {'Train':>6} {'MedMAPE':>9} {'W30%':>7}")
        print(f"  {'-'*76}")
        for r in all_results:
            print(f"  {r['appliance']:<20} {r['datasets']:<30} "
                  f"{r['n_train']:>6} {r['median_mape_pct']:>8.1f}% {r['within_30_pct']:>6.1f}%")

    if refit_results:
        pd.DataFrame(refit_results).to_csv(REFIT_OUT/"refit_summary.csv", index=False)
        print(f"\n\n{'='*70}")
        print(f"  REFIT TEST SUMMARY (held-out {int((1-REFIT_TRAIN_RATIO)*100)}% of houses)")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<20} {'Houses':>7} {'Months':>7} {'MAE':>8} {'MedMAPE':>9} {'W30%':>7}")
        print(f"  {'-'*62}")
        for r in refit_results:
            print(f"  {r['appliance']:<20} {r['n_houses']:>7} {r['n_months']:>7} "
                  f"{r['mae']:>8.3f} {r['med_mape']:>8.1f}% {r['w30']:>6.1f}%")

    print(f"\n{'='*70}\n  TRAINING COMPLETE — VARIANT E\n{'='*70}\n")


if __name__ == "__main__":
    run_model()
