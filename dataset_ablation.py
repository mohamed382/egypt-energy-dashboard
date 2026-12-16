"""
=============================================================================
  DATASET ABLATION STUDY
  ----------------------
  Tests every combination of datasets per appliance to find which subset
  gives the best W30% and MedMAPE.

  For each appliance, tries all 2^N subsets of available datasets
  (minimum 1 dataset, must include at least MIN_HOUSES houses total).

  Uses Variant C algorithm per appliance:
    FRIDGE          → MLP
    WASHING_MACHINE → LightGBM two-stage
    WATER_HEATER    → LightGBM two-stage regularized
    AC              → LightGBM

  OUTPUT → ablation_results/
             ablation_summary.csv   (all combinations ranked by W30%)
             ablation_best.csv      (best combination per appliance)
=============================================================================
"""

import warnings
import pickle
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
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
OUTPUT_DIR   = Path(r"W:\Projects\Grad Project\ablation_results")

TEST_RATIO   = 0.20
SEED         = 42
MAPE_MIN_KWH = 0.5
MIN_HOUSES   = 3
MIN_MONTHS   = 20
MIN_AVG_KWH  = 0.1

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
    "AC": dict(n_estimators_grid=[100,200,300], max_depth=5, num_leaves=31,
               min_child_samples=5, min_child_weight=1e-3,
               subsample=0.8, colsample_bytree=0.8, learning_rate=0.05,
               reg_alpha=0.0, reg_lambda=0.0),
    "WASHING_MACHINE": dict(n_estimators_grid=[100,200,300], max_depth=5, num_leaves=31,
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


def train_mlp(X, y, input_dim):
    model     = ApplianceMLP(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5, min_lr=1e-5)
    criterion = nn.HuberLoss(delta=1.0)
    n_val     = max(1, int(len(X) * 0.15))
    perm      = np.random.permutation(len(X))
    vi, ti    = perm[:n_val], perm[n_val:]
    Xtr, ytr  = torch.FloatTensor(X[ti]), torch.FloatTensor(y[ti])
    Xvl, yvl  = torch.FloatTensor(X[vi]), torch.FloatTensor(y[vi])
    loader    = DataLoader(TensorDataset(Xtr, ytr), batch_size=min(BATCH_SIZE, len(Xtr)), shuffle=True)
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
            best_val, best_state, pat = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= PATIENCE: break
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
    tscv = TimeSeriesSplit(n_splits=min(5, max(2, len(X)//10)))
    for n in cfg["n_estimators_grid"]:
        maes = []
        for tr, val in tscv.split(X):
            if len(tr) < 5: continue
            m = lgb.LGBMRegressor(n_estimators=n, max_depth=cfg["max_depth"],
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
    model = lgb.LGBMRegressor(n_estimators=best_n, max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        min_child_weight=cfg.get("min_child_weight", 1e-3),
        subsample=cfg["subsample"], colsample_bytree=cfg["colsample_bytree"],
        reg_alpha=cfg.get("reg_alpha", 0), reg_lambda=cfg.get("reg_lambda", 0),
        random_state=SEED, verbose=-1)
    model.fit(X, y, feature_name=feat_names)
    return model

# =============================================================================
#  TRAIN & EVALUATE ONE COMBINATION
# =============================================================================

def evaluate_combination(df_subset, app_col):
    """Train and evaluate on a given dataset subset. Returns metrics dict."""
    df = df_subset.copy()
    df = df.dropna(subset=["kwh_total"])

    house_avg    = df.groupby("house_id")["kwh_total"].mean()
    valid_houses = house_avg[house_avg >= MIN_AVG_KWH].index
    df = df[df["house_id"].isin(valid_houses)].copy()

    if df["house_id"].nunique() < MIN_HOUSES or len(df) < MIN_MONTHS:
        return None

    # house_usage_intensity
    global_avg = df["kwh_total"].mean()
    df["house_usage_intensity"] = df["house_id"].map(
        df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6))

    feat_cols = [c for c in df.columns if c not in NON_FEATURE_COLS
                 and pd.api.types.is_numeric_dtype(df[c])]

    # Split
    np.random.seed(SEED)
    test_idx = []
    for hid, grp in df.groupby("house_id"):
        test_idx.extend(grp.sample(n=max(1, int(len(grp)*TEST_RATIO)),
                                    random_state=SEED).index.tolist())
    test_df  = df.loc[test_idx].copy().reset_index(drop=True)
    train_df = df.drop(index=test_idx).copy().reset_index(drop=True)
    train_df = train_df[train_df["is_vacant"] == 0].copy()

    if len(train_df) < 10 or len(test_df) < 5:
        return None

    # Prepare X, y
    def prep(src, fit=False, scaler=None, medians=None, hmeans=None):
        X = src[feat_cols].copy()
        lag_cols = [c for c in feat_cols if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]
        hm = hmeans or {}
        if fit:
            hm = src.groupby("house_id")["kwh_total"].mean().to_dict()
        for col in lag_cols:
            for hid, hm_val in hm.items():
                mask = (src["house_id"] == hid) & X[col].isna()
                X.loc[mask, col] = hm_val
        if fit:
            medians = X.median()
        X = X.fillna(medians)
        if fit:
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
        else:
            Xs = scaler.transform(X)
        return Xs, src["kwh_total"].values.astype(float), scaler, medians, hm

    X_train, y_train, scaler, medians, hmeans = prep(train_df, fit=True)[:5]
    X_test,  y_test,  *_                      = prep(test_df, fit=False,
                                                      scaler=scaler, medians=medians, hmeans=hmeans)

    use_mlp      = app_col in MLP_APPLIANCES
    is_two_stage = app_col in TWO_STAGE_APPLIANCES

    try:
        if use_mlp:
            model = train_mlp(X_train, y_train, X_train.shape[1])
            preds = predict_mlp(model, X_test)
        elif is_two_stage:
            thresh   = TWO_STAGE_THRESH[app_col]
            y_bin    = (y_train > thresh).astype(int)
            clf      = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
            clf.fit(X_train, y_bin)
            active   = y_train > thresh
            if active.sum() < 5:
                return None
            reg   = train_lgbm(X_train[active], y_train[active], feat_cols, app_col)
            prob  = clf.predict_proba(X_test)[:, 1]
            preds = np.clip(reg.predict(X_test), 0, None)
            preds[prob < 0.5] = 0.0
        else:
            model = train_lgbm(X_train, y_train, feat_cols, app_col)
            preds = np.clip(model.predict(X_test), 0, None)
    except Exception as e:
        return None

    mask = y_test >= MAPE_MIN_KWH
    if mask.sum() == 0:
        return None

    mape_vals = np.abs((y_test[mask] - preds[mask]) / y_test[mask]) * 100
    return {
        "w30"     : round(float((mape_vals <= 30).mean() * 100), 1),
        "med_mape": round(float(np.median(mape_vals)), 1),
        "mae"     : round(float(mean_absolute_error(y_test, preds)), 4),
        "n_houses": int(df["house_id"].nunique()),
        "n_months": int(len(df)),
        "n_test"  : int(mask.sum()),
    }

# =============================================================================
#  MAIN
# =============================================================================

def run_ablation():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    appliances = {
        "FRIDGE"         : ["PLEGMA", "DEDDIAG", "ENERTALK", "UKDALE"],
        "WASHING_MACHINE": ["PLEGMA", "DEDDIAG", "ENERTALK", "UKDALE"],
        "WATER_HEATER"   : ["PLEGMA", "UKDALE"],
        "AC"             : ["PLEGMA"],
    }

    print(f"\n{'='*70}")
    print(f"  DATASET ABLATION STUDY")
    print(f"  Testing all dataset combinations per appliance")
    print(f"{'='*70}")

    all_rows  = []
    best_rows = []

    for app_col, datasets in appliances.items():
        if len(datasets) == 1:
            print(f"\n  {app_col}: only one dataset ({datasets[0]}) — skipping ablation")
            continue

        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {app_col}  |  Datasets: {datasets}")
        print(f"{'='*70}")

        # Load full combined CSV
        path = COMBINED_DIR / f"combined_{app_col}_all.csv"
        if not path.exists():
            print(f"  [SKIP] {path.name} not found")
            continue
        full_df = pd.read_csv(path)
        full_df["yearmonth"] = full_df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))
        full_df = full_df.sort_values(["house_id", "yearmonth"]).reset_index(drop=True)

        # Generate all non-empty subsets
        best_w30, best_combo, best_result = -1, None, None
        combo_results = []

        for r in range(1, len(datasets) + 1):
            for combo in itertools.combinations(datasets, r):
                subset = full_df[full_df["dataset"].isin(combo)].copy()
                label  = "+".join(sorted(combo))

                print(f"  Testing: {label:<40}", end=" ", flush=True)
                result = evaluate_combination(subset, app_col)

                if result is None:
                    print("SKIP (insufficient data)")
                    continue

                print(f"W30%={result['w30']:5.1f}%  MedMAPE={result['med_mape']:5.1f}%  "
                      f"houses={result['n_houses']}  months={result['n_months']}")

                combo_results.append({
                    "appliance": app_col,
                    "datasets" : label,
                    "n_datasets": len(combo),
                    **result,
                })
                all_rows.append(combo_results[-1])

                if result["w30"] > best_w30:
                    best_w30, best_combo, best_result = result["w30"], label, result

        if best_combo:
            print(f"\n  ★ BEST for {app_col}: {best_combo}  →  W30%={best_w30:.1f}%  "
                  f"MedMAPE={best_result['med_mape']:.1f}%")
            best_rows.append({
                "appliance"     : app_col,
                "best_datasets" : best_combo,
                "w30_pct"       : best_w30,
                "med_mape_pct"  : best_result["med_mape"],
                "mae_kwh"       : best_result["mae"],
                "n_houses"      : best_result["n_houses"],
                "n_months"      : best_result["n_months"],
            })

        # Per-appliance ranking
        if combo_results:
            ranked = sorted(combo_results, key=lambda x: -x["w30"])
            print(f"\n  Full ranking for {app_col}:")
            print(f"  {'Datasets':<45} {'W30%':>7} {'MedMAPE':>9} {'Houses':>7} {'Months':>7}")
            print(f"  {'-'*78}")
            for r in ranked:
                print(f"  {r['datasets']:<45} {r['w30']:>6.1f}% "
                      f"{r['med_mape']:>8.1f}% {r['n_houses']:>7} {r['n_months']:>7}")

    # Save results
    if all_rows:
        all_df = pd.DataFrame(all_rows).sort_values(["appliance", "w30"], ascending=[True, False])
        all_df.to_csv(OUTPUT_DIR / "ablation_summary.csv", index=False)
        print(f"\n  Full results → ablation_results/ablation_summary.csv")

    if best_rows:
        best_df = pd.DataFrame(best_rows)
        best_df.to_csv(OUTPUT_DIR / "ablation_best.csv", index=False)
        print(f"\n{'='*70}")
        print(f"  BEST DATASET COMBINATION PER APPLIANCE")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<20} {'Best Datasets':<40} {'W30%':>7} {'MedMAPE':>9}")
        print(f"  {'-'*80}")
        for r in best_rows:
            print(f"  {r['appliance']:<20} {r['best_datasets']:<40} "
                  f"{r['w30_pct']:>6.1f}% {r['med_mape_pct']:>8.1f}%")

    print(f"\n{'='*70}\n  ABLATION COMPLETE\n{'='*70}\n")


if __name__ == "__main__":
    run_ablation()
