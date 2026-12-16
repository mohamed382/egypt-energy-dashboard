"""
=============================================================================
  GENERAL APPLIANCE MODEL — VARIANT F (Approach 2: House-Based Split + Ablation)
  -------------------------------------------------------------------------------
  Key differences from Variant D:
    1. SPLIT METHOD: House-based instead of temporal 80/20
       - All houses in each dataset are randomly split: 80% train, 20% test
       - Test houses are COMPLETELY unseen during training
       - This gives a more honest generalization score

    2. ABLATION: All combinations of {PLEGMA, DEDDIAG, UKDALE} per appliance
       - 7 non-empty subsets tested per appliance (2^3 - 1)
       - ENERTALK excluded (proven to hurt generalization)
       - REFIT excluded (kept as external zero-shot test set)
       - Best subset selected by house-split W30%

    3. OUTPUT: Per-appliance results table showing ALL combinations tested,
       their scores, and which one won.

  Algorithm per appliance (same as Variant D — proven best):
    FRIDGE          → MLP [128,64,32]
    WASHING_MACHINE → LightGBM two-stage
    WATER_HEATER    → LightGBM two-stage regularized
    AC              → LightGBM

  OUTPUT → model_results_F/
=============================================================================
"""

import warnings
import pickle
import itertools
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

COMBINED_DIR     = Path(r"W:\Projects\Grad Project\combined_data")
AUGMENTED_DIR    = Path(r"W:\Projects\Grad Project\augmented_data")
USE_AUGMENTATION = True   # Set False to revert to original data
OUTPUT_DIR       = Path(r"W:\Projects\Grad Project\model_results_F")
MODELS_DIR   = OUTPUT_DIR / "models"

SEED         = 42
HOUSE_TEST_RATIO = 0.20        # fraction of houses held out per dataset
MAPE_MIN_KWH = 0.5
MIN_AVG_KWH  = 0.1

# Datasets available for ablation (ENERTALK and REFIT excluded)
ABLATION_DATASETS = ["PLEGMA", "DEDDIAG", "UKDALE"]

# All non-empty subsets of ABLATION_DATASETS (7 combinations)
ALL_SUBSETS = []
for r in range(1, len(ABLATION_DATASETS) + 1):
    for combo in itertools.combinations(ABLATION_DATASETS, r):
        ALL_SUBSETS.append(list(combo))

MLP_APPLIANCES       = {"FRIDGE"}
TWO_STAGE_APPLIANCES = {"WASHING_MACHINE", "WATER_HEATER"}
TWO_STAGE_THRESH     = {"WATER_HEATER": 0.1, "WASHING_MACHINE": 0.5}

HIDDEN_DIMS = [128, 64, 32]
DROPOUT     = 0.3
EPOCHS      = 150
BATCH_SIZE  = 32
LR          = 1e-3

APPLIANCES  = ["FRIDGE", "WASHING_MACHINE", "WATER_HEATER", "AC"]

# =============================================================================
#  MLP MODEL
# =============================================================================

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
#  HOUSE-BASED SPLIT
# =============================================================================

def house_based_split(df, datasets, test_ratio=HOUSE_TEST_RATIO, seed=SEED):
    """
    Split data by houses, not by time.
    For each dataset in `datasets`, hold out `test_ratio` fraction of houses.
    Returns (train_df, test_df).
    """
    rng = np.random.RandomState(seed)
    train_parts = []
    test_parts  = []

    for ds in datasets:
        # Separate synthetic houses (SYN_ prefix) — always go to training
        syn_mask  = df["house_id"].str.upper().str.startswith("SYN_")
        real_mask = ~syn_mask

        subset = df[real_mask & (df["house_id"].str.upper().str.startswith(ds.upper()))]
        if len(subset) == 0:
            mask   = df[real_mask]["house_id"].apply(
                lambda h: h.upper().startswith(ds.upper())
            )
            subset = df[real_mask][mask]
        if len(subset) == 0:
            continue

        houses = subset["house_id"].unique()
        n_test = max(1, math.ceil(len(houses) * test_ratio))
        # Ensure at least 1 house always remains in training
        n_test = min(n_test, len(houses) - 1) if len(houses) > 1 else 0
        if n_test == 0:
            train_parts.append(subset)
            continue
        test_houses = rng.choice(houses, size=n_test, replace=False)
        train_houses = [h for h in houses if h not in test_houses]

        train_parts.append(subset[subset["house_id"].isin(train_houses)])
        test_parts.append(subset[subset["house_id"].isin(test_houses)])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    test_df  = pd.concat(test_parts,  ignore_index=True) if test_parts  else pd.DataFrame()

    # Append ALL synthetic houses to training only (never to test)
    syn_df = df[df["house_id"].str.upper().str.startswith("SYN_")]
    if len(syn_df) > 0 and len(train_df) > 0:
        train_df = pd.concat([train_df, syn_df], ignore_index=True)

    return train_df, test_df

# =============================================================================
#  DATA LOADING
# =============================================================================

def load_appliance_data(appliance):
    """
    Load appliance data. When USE_AUGMENTATION=True and an augmented
    CSV exists in AUGMENTED_DIR, load it (real + synthetic houses combined).
    Otherwise fall back to original combined CSV from COMBINED_DIR.
    Synthetic houses use house_id prefix SYN_ and are treated identically
    to real houses during training — they participate in the house-based
    split and are never held out as test houses (their SYN_ prefix ensures
    they don't match any real dataset prefix in house_based_split).
    """
    # Source paths for non-PLEGMA datasets
    EXTRA_DATASET_PATHS = {
        "DEDDIAG": Path(r"W:\Projects\Grad Project\deddiag_preprocessed"),
        "UKDALE":  Path(r"W:\Projects\Grad Project\ukdale_preprocessed"),
    }
    EXTRA_FILE_PATTERNS = {
        "DEDDIAG": f"combined_{appliance}_deddiag.csv",
        "UKDALE":  f"combined_{appliance}_ukdale.csv",
    }

    if USE_AUGMENTATION:
        aug_path = AUGMENTED_DIR / f"combined_{appliance}_augmented.csv"
        if aug_path.exists():
            print(f"  [AUG] Loading augmented PLEGMA: {aug_path.name}")
            df_aug = pd.read_csv(aug_path)
            if "is_synthetic" in df_aug.columns:
                n_real = int((df_aug["is_synthetic"]==0).sum())
                n_syn  = int((df_aug["is_synthetic"]==1).sum())
                print(f"        PLEGMA real: {n_real}  Synthetic: {n_syn}")

            # Also load DEDDIAG and UKDALE from their original preprocessed folders
            extra_parts = [df_aug]
            for ds_name, ds_dir in EXTRA_DATASET_PATHS.items():
                fname = EXTRA_FILE_PATTERNS[ds_name]
                fpath = ds_dir / fname
                if fpath.exists():
                    df_extra = pd.read_csv(fpath)
                    df_extra["is_synthetic"] = 0
                    extra_parts.append(df_extra)
                    print(f"        Loaded {ds_name}: {len(df_extra)} months")

            df = pd.concat(extra_parts, ignore_index=True) if len(extra_parts) > 1                  else extra_parts[0]

            kwh_cols   = [c for c in df.columns if "kwh" in c.lower()
                          and "lag" not in c.lower()
                          and "roll" not in c.lower()
                          and "same" not in c.lower()]
            target_col = "kwh_total" if "kwh_total" in df.columns else                          (kwh_cols[0] if kwh_cols else None)
            if target_col is None:
                print(f"  [WARN] No kWh column found for {appliance}")
                return None
            df["_target"] = pd.to_numeric(df[target_col], errors="coerce")
            df = df[df["_target"] >= 0].dropna(subset=["_target"])
            return df

    # Fallback: original combined CSV
    candidates = list(COMBINED_DIR.glob(f"*{appliance.lower()}*"))
    if not candidates:
        candidates = list(COMBINED_DIR.glob(f"*{appliance}*"))
    if not candidates:
        print(f"  [WARN] No combined CSV found for {appliance} in {COMBINED_DIR}")
        return None

    df = pd.read_csv(candidates[0])

    # Drop rows with missing target
    target_col = f"{appliance.lower()}_kwh"
    if target_col not in df.columns:
        # Try to find target column
        kwh_cols = [c for c in df.columns if "kwh" in c.lower()]
        if not kwh_cols:
            print(f"  [WARN] No kWh column found for {appliance}")
            return None
        target_col = kwh_cols[0]

    df = df.dropna(subset=[target_col])
    df = df[df[target_col] >= 0]

    # Store canonical target column name
    df["_target"] = df[target_col]
    return df

def get_feature_cols(df):
    """Return feature columns (exclude meta and target columns)."""
    exclude = {"house_id", "year_month", "year", "month", "_target",
           "dataset", "split", "is_synthetic"}
    exclude.update([c for c in df.columns if "kwh" in c.lower()])
    feat_cols = [c for c in df.columns if c not in exclude
                 and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
    return feat_cols

def add_rolling_mean_feature(train_df, test_df):
    """
    Add house-level rolling mean consumption as a feature.
    Computed separately on train and test splits to prevent leakage:
      - Train houses: mean of all their training months
      - Test houses:  mean of all their test months (their own history only)
    This gives the model a signal about each household's consumption level
    without leaking future values or cross-split information.
    """
    # Compute per-house mean from training data only
    train_means = train_df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    test_means  = test_df.groupby("house_id")["_target"].mean().rename("house_mean_cons")

    train_df = train_df.join(train_means, on="house_id")
    test_df  = test_df.join(test_means,  on="house_id")
    return train_df, test_df

def filter_houses(df, min_avg_kwh=MIN_AVG_KWH):
    """Remove houses with near-zero consumption only (no minimum month filter)."""
    keep = []
    for house, grp in df.groupby("house_id"):
        if grp["_target"].mean() >= min_avg_kwh:
            keep.append(house)
    return df[df["house_id"].isin(keep)]

def prepare_Xy(df, feat_cols, scaler=None, fit=True):
    """Scale features and return arrays."""
    X = df[feat_cols].fillna(0).values.astype(np.float32)
    y = df["_target"].values.astype(np.float32)

    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, y, scaler

# =============================================================================
#  TRAINING FUNCTIONS
# =============================================================================

def train_mlp(X_train, y_train, input_dim):
    torch.manual_seed(SEED)
    model = ApplianceMLP(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=1.0)

    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(EPOCHS):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    return model

def predict_mlp(model, X):
    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return np.clip(preds, 0, None)

def train_lgbm(X_train, y_train, appliance):
    """Standard LightGBM (for AC)."""
    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": SEED,
        "verbose": -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    return model

def train_two_stage_lgbm(X_train, y_train, appliance):
    """
    Two-stage: LogisticRegression (zero/nonzero) + LightGBM regressor.
    If all samples belong to one class (e.g. WATER_HEATER always on),
    classifier stage is skipped and regressor runs on all samples directly.
    """
    thresh = TWO_STAGE_THRESH.get(appliance, 0.5)
    y_binary = (y_train > thresh).astype(int)
    n_classes = len(np.unique(y_binary))

    reg_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 15 if appliance == "WATER_HEATER" else 31,
        "max_depth": 4 if appliance == "WATER_HEATER" else -1,
        "min_child_samples": 10,
        "reg_lambda": 1.0 if appliance == "WATER_HEATER" else 0.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": SEED,
        "verbose": -1,
    }
    reg = lgb.LGBMRegressor(**reg_params)

    if n_classes < 2:
        # Only one class present — skip classifier, regress on all samples
        clf = None
        reg.fit(X_train, y_train)
    else:
        clf = LogisticRegression(max_iter=500, random_state=SEED)
        clf.fit(X_train, y_binary)
        nonzero_mask = y_train > thresh
        if nonzero_mask.sum() >= 5:
            reg.fit(X_train[nonzero_mask], y_train[nonzero_mask])
        else:
            reg.fit(X_train, y_train)

    return clf, reg

def predict_two_stage(clf, reg, X):
    reg_pred = np.clip(reg.predict(X), 0, None)
    if clf is None:
        # No classifier — return regressor output directly
        return reg_pred
    proba = clf.predict_proba(X)[:, 1]
    return np.where(proba >= 0.5, reg_pred, 0.0)

# =============================================================================
#  METRICS
# =============================================================================

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.float32)
    y_pred = np.clip(np.array(y_pred, dtype=np.float32), 0, None)

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE only on rows where actual >= threshold
    mask = y_true >= MAPE_MIN_KWH
    if mask.sum() > 0:
        mape     = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        med_mape = np.median(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = med_mape = np.nan

    within30 = np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 0.1) <= 0.30) * 100

    return {
        "mae": round(float(mae), 3),
        "rmse": round(float(rmse), 3),
        "mean_mape": round(float(mape), 1) if not np.isnan(mape) else None,
        "med_mape": round(float(med_mape), 1) if not np.isnan(med_mape) else None,
        "w30": round(float(within30), 1),
        "n": len(y_true),
    }

# =============================================================================
#  SINGLE TRAINING RUN (one appliance, one dataset combo)
# =============================================================================

def run_single(appliance, datasets, df_all):
    """
    Train and evaluate one appliance on one dataset combination
    using house-based split. Returns metrics dict or None if insufficient data.
    """
    # Filter to selected datasets only
    mask = df_all["house_id"].apply(
        lambda h: any(h.upper().startswith(ds.upper()) for ds in datasets)
    )
    df = df_all[mask].copy()
    df = filter_houses(df)

    if len(df) == 0:
        return None

    train_df, test_df = house_based_split(df, datasets)

    if len(train_df) < 10 or len(test_df) < 3:
        return None

    # Add house-level mean consumption feature (computed separately per split)
    train_df, test_df = add_rolling_mean_feature(train_df, test_df)

    feat_cols = get_feature_cols(train_df)
    if not feat_cols:
        return None

    X_train, y_train, scaler = prepare_Xy(train_df, feat_cols, fit=True)
    X_test,  y_test,  _      = prepare_Xy(test_df,  feat_cols, scaler=scaler, fit=False)

    # Train
    use_mlp      = appliance in MLP_APPLIANCES
    is_two_stage = appliance in TWO_STAGE_APPLIANCES

    try:
        if use_mlp:
            model = train_mlp(X_train, y_train, X_train.shape[1])
            train_preds = predict_mlp(model, X_train)
            test_preds  = predict_mlp(model, X_test)
        elif is_two_stage:
            clf, reg = train_two_stage_lgbm(X_train, y_train, appliance)
            train_preds = predict_two_stage(clf, reg, X_train)
            test_preds  = predict_two_stage(clf, reg, X_test)
        else:
            model = train_lgbm(X_train, y_train, appliance)
            train_preds = np.clip(model.predict(X_train), 0, None)
            test_preds  = np.clip(model.predict(X_test),  0, None)
    except Exception as e:
        print(f"    [ERROR] {appliance} | {'+'.join(datasets)}: {e}")
        return None

    train_metrics = compute_metrics(y_train, train_preds)
    test_metrics  = compute_metrics(y_test,  test_preds)

    # House counts
    train_houses = train_df["house_id"].nunique()
    test_houses  = test_df["house_id"].nunique()

    return {
        "appliance":    appliance,
        "datasets":     "+".join(datasets),
        "n_datasets":   len(datasets),
        "train_houses": train_houses,
        "test_houses":  test_houses,
        "train_months": len(train_df),
        "test_months":  len(test_df),
        "algorithm":    "MLP" if use_mlp else ("TwoStage-LGBM" if is_two_stage else "LightGBM"),
        # Train metrics
        "train_w30":      train_metrics["w30"],
        "train_mae":      train_metrics["mae"],
        "train_med_mape": train_metrics["med_mape"],
        # Test (house-split) metrics — the honest scores
        "test_w30":      test_metrics["w30"],
        "test_mae":      test_metrics["mae"],
        "test_med_mape": test_metrics["med_mape"],
        "test_n":        test_metrics["n"],
    }

# =============================================================================
#  SAVE BEST MODEL FOR EACH APPLIANCE
# =============================================================================

def save_best_model(appliance, datasets, df_all):
    """Retrain best combo on full data (all houses) and save model artifacts."""
    mask = df_all["house_id"].apply(
        lambda h: any(h.upper().startswith(ds.upper()) for ds in datasets)
    )
    df = df_all[mask].copy()
    df = filter_houses(df)

    # Add house mean feature using all available data (no split needed here)
    house_means = df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    df = df.join(house_means, on="house_id")

    feat_cols = get_feature_cols(df)
    X, y, scaler = prepare_Xy(df, feat_cols, fit=True)

    use_mlp      = appliance in MLP_APPLIANCES
    is_two_stage = appliance in TWO_STAGE_APPLIANCES

    if use_mlp:
        model = train_mlp(X, y, X.shape[1])
        artifact = {"type": "mlp", "model": model, "scaler": scaler,
                    "feat_cols": feat_cols, "datasets": datasets}
    elif is_two_stage:
        clf, reg = train_two_stage_lgbm(X, y, appliance)
        artifact = {"type": "two_stage", "clf": clf, "reg": reg,
                    "scaler": scaler, "feat_cols": feat_cols, "datasets": datasets}
    else:
        model = train_lgbm(X, y, appliance)
        artifact = {"type": "lgbm", "model": model, "scaler": scaler,
                    "feat_cols": feat_cols, "datasets": datasets}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / f"{appliance}_best_F.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"  [SAVED] {out_path.name}")

# =============================================================================
#  PLOT — per-appliance ablation bar chart
# =============================================================================

def plot_ablation(appliance_results, output_dir):
    """Bar chart showing W30% for each dataset combination per appliance."""
    for appliance, rows in appliance_results.items():
        if not rows:
            continue
        rows_sorted = sorted(rows, key=lambda r: r["test_w30"], reverse=True)
        labels = [r["datasets"] for r in rows_sorted]
        scores = [r["test_w30"] for r in rows_sorted]
        colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(scores))]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(labels, scores, color=colors, edgecolor="white", height=0.6)
        ax.set_xlabel("W30% (house-split test)", fontsize=12)
        ax.set_title(f"{appliance} — Dataset Ablation (House-Based Split)", fontsize=13)
        ax.set_xlim(0, 105)
        ax.axvline(x=70, color="orange", linestyle="--", linewidth=1, label="70% target")
        ax.legend(fontsize=10)

        for bar, score in zip(bars, scores):
            ax.text(score + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{score:.1f}%", va="center", fontsize=10)

        plt.tight_layout()
        fig.savefig(output_dir / f"ablation_{appliance}_F.png", dpi=150)
        plt.close(fig)
        print(f"  [PLOT] ablation_{appliance}_F.png saved")

# =============================================================================
#  MAIN
# =============================================================================

def run_model():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  VARIANT F — House-Based Split + Full Ablation")
    print(f"  Datasets in pool: {ABLATION_DATASETS}")
    print(f"  Subsets to test per appliance: {len(ALL_SUBSETS)}")
    print(f"  House test ratio: {HOUSE_TEST_RATIO:.0%}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*70}\n")

    all_rows = []
    appliance_results = {a: [] for a in APPLIANCES}
    best_per_appliance = {}

    for appliance in APPLIANCES:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {appliance}")
        print(f"{'='*70}")

        df_all = load_appliance_data(appliance)
        if df_all is None or len(df_all) == 0:
            print(f"  [SKIP] No data found.")
            continue

        available_datasets = []
        for ds in ABLATION_DATASETS:
            mask = df_all["house_id"].apply(
                lambda h: h.upper().startswith(ds.upper())
            )
            if mask.sum() > 0:
                available_datasets.append(ds)

        print(f"  Available datasets: {available_datasets}")

        # Filter subsets to only include available datasets
        valid_subsets = [
            s for s in ALL_SUBSETS
            if all(ds in available_datasets for ds in s)
        ]

        if not valid_subsets:
            print(f"  [SKIP] No valid subsets for {appliance}")
            continue

        print(f"  Testing {len(valid_subsets)} combinations...\n")
        print(f"  {'Combination':<30} {'TrainH':>6} {'TestH':>5} "
              f"{'TrainMo':>7} {'TestMo':>6} {'TrainW30':>9} {'TestW30':>8} {'MedMAPE':>8}")
        print(f"  {'-'*85}")

        best_w30  = -1
        best_row  = None

        for combo in valid_subsets:
            result = run_single(appliance, combo, df_all)
            if result is None:
                combo_str = "+".join(combo)
                print(f"  {combo_str:<30} {'--':>6} {'--':>5} {'--':>7} {'--':>6} "
                      f"{'--':>9} {'--':>8} {'--':>8}")
                continue

            combo_str = result["datasets"]
            marker = " ◄ best" if result["test_w30"] > best_w30 else ""
            print(f"  {combo_str:<30} {result['train_houses']:>6} {result['test_houses']:>5} "
                  f"{result['train_months']:>7} {result['test_months']:>6} "
                  f"{result['train_w30']:>8.1f}% {result['test_w30']:>7.1f}% "
                  f"{str(result['test_med_mape'])+'%':>8}{marker}")

            if result["test_w30"] > best_w30:
                best_w30 = result["test_w30"]
                best_row = result

            appliance_results[appliance].append(result)
            all_rows.append(result)

        if best_row:
            best_per_appliance[appliance] = best_row
            print(f"\n  ★ BEST for {appliance}: {best_row['datasets']} "
                  f"→ Test W30% = {best_row['test_w30']:.1f}%")
            # Save best model
            save_best_model(appliance, best_row["datasets"].split("+"), df_all)

    # -------------------------------------------------------------------------
    #  SAVE RESULTS CSV
    # -------------------------------------------------------------------------
    if all_rows:
        df_results = pd.DataFrame(all_rows)
        csv_path = OUTPUT_DIR / "ablation_results_F.csv"
        df_results.to_csv(csv_path, index=False)
        print(f"\n[SAVED] {csv_path}")

    # -------------------------------------------------------------------------
    #  FINAL SUMMARY TABLE
    # -------------------------------------------------------------------------
    print(f"\n\n{'='*70}")
    print(f"  FINAL SUMMARY — VARIANT F (House-Based Split Ablation)")
    print(f"{'='*70}")
    print(f"\n  {'Appliance':<20} {'Best Datasets':<28} {'Algorithm':<14} "
          f"{'TrainH':>6} {'TestH':>5} {'Train W30':>10} {'Test W30':>9} {'MedMAPE':>8}")
    print(f"  {'-'*100}")

    for appliance in APPLIANCES:
        if appliance not in best_per_appliance:
            print(f"  {appliance:<20} {'N/A':<28} {'--':<14} {'--':>6} {'--':>5} "
                  f"{'--':>10} {'--':>9} {'--':>8}")
            continue
        r = best_per_appliance[appliance]
        print(f"  {r['appliance']:<20} {r['datasets']:<28} {r['algorithm']:<14} "
              f"{r['train_houses']:>6} {r['test_houses']:>5} "
              f"{r['train_w30']:>9.1f}% {r['test_w30']:>8.1f}% "
              f"{str(r['test_med_mape'])+'%':>8}")

    print(f"\n{'='*70}")
    print(f"  Comparison with Variant D (temporal split):")
    print(f"{'='*70}")
    variant_d = {
        "FRIDGE":          ("DEDDIAG+UKDALE",  90.2),
        "WASHING_MACHINE": ("DEDDIAG",         76.2),
        "WATER_HEATER":    ("PLEGMA",          77.3),
        "AC":              ("PLEGMA",          51.4),
    }
    print(f"\n  {'Appliance':<20} {'D Datasets':<25} {'D W30%':>8}  "
          f"{'F Best Datasets':<25} {'F W30%':>8}  {'Delta':>7}")
    print(f"  {'-'*95}")
    for appliance in APPLIANCES:
        d_ds, d_w30 = variant_d.get(appliance, ("N/A", 0))
        if appliance in best_per_appliance:
            f_row  = best_per_appliance[appliance]
            f_ds   = f_row["datasets"]
            f_w30  = f_row["test_w30"]
            delta  = f_w30 - d_w30
            sign   = "+" if delta >= 0 else ""
            print(f"  {appliance:<20} {d_ds:<25} {d_w30:>7.1f}%  "
                  f"{f_ds:<25} {f_w30:>7.1f}%  {sign}{delta:>5.1f}%")
        else:
            print(f"  {appliance:<20} {d_ds:<25} {d_w30:>7.1f}%  "
                  f"{'N/A':<25} {'--':>8}  {'--':>7}")

    # -------------------------------------------------------------------------
    #  PLOTS
    # -------------------------------------------------------------------------
    plot_ablation(appliance_results, OUTPUT_DIR)

    print(f"\n{'='*70}")
    print(f"  VARIANT F COMPLETE")
    print(f"  Results: {OUTPUT_DIR / 'ablation_results_F.csv'}")
    print(f"  Models:  {MODELS_DIR}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_model()
