"""
=============================================================================
  PLEGMA MODEL TRAINING & PREDICTION
  ------------------------------------
  Reads combined CSVs from preprocessed_data/ and trains one model per
  appliance type, then outputs predictions.

  OUTPUT  →  model_results/
               predictions_<appliance>.csv
               feature_importance_<appliance>.png
               models/
                 model_<appliance>.pkl
                 scaler_<appliance>.pkl

  TRAIN : all months before September 2023
  TEST  : September 2023 onwards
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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

PREPROCESSED_DIR = Path("preprocessed_data")
OUTPUT_DIR       = Path("model_results")
MODELS_DIR       = OUTPUT_DIR / "models"

# Random split ratio (fraction used for test)
TEST_RATIO = 0.20

# Two-stage appliances — use canonical names
TWO_STAGE_APPLIANCES = {"WASHING_MACHINE", "WATER_HEATER"}

# Skip these appliances entirely
SKIP_APPLIANCES = {"dishwasher", "kettle"}

# Minimum requirements to train a model
MIN_HOUSES = 3
MIN_MONTHS = 20

# Random seed
SEED = 42

# Cross-validation folds
N_CV_FOLDS = 5

# =============================================================================
#  FEATURE COLUMNS
# =============================================================================

# Columns that are NOT features (identifiers, targets, flags)
NON_FEATURE_COLS = {
    "house_id", "appliance", "yearmonth",
    "kwh_total", "active_min_total",
    "is_device_off", "is_vacant",
}

def get_feature_cols(df: pd.DataFrame) -> list:
    """Return all numeric columns usable as features."""
    exclude = NON_FEATURE_COLS
    feat_cols = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feat_cols.append(col)
    return feat_cols

# =============================================================================
#  DATA LOADING & SPLITTING
# =============================================================================

def load_and_split(app_col: str):
    """
    Load combined CSV for an appliance and split into train/test.
    Uses random row-level split (20% test) so every house contributes
    to both train and test regardless of time period.
    Returns: train_df, test_df, feature_cols
    """
    path = PREPROCESSED_DIR / f"combined_{app_col}.csv"
    if not path.exists():
        print(f"  [SKIP] No data file for {app_col}")
        return None, None, None

    df = pd.read_csv(path)
    df["yearmonth"] = df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))
    df = df.sort_values(["house_id","yearmonth"]).reset_index(drop=True)

    # Remove rows with no target
    df = df.dropna(subset=["kwh_total"])

    # Check minimum requirements
    n_houses = df["house_id"].nunique()
    n_months = len(df)
    if n_houses < MIN_HOUSES or n_months < MIN_MONTHS:
        print(f"  [SKIP] Only {n_houses} houses and {n_months} months — below minimum threshold")
        return None, None, None

    # Random split — stratified by house so each house appears in both sets
    np.random.seed(SEED)
    test_idx = []
    for house_id, group in df.groupby("house_id"):
        n_test = max(1, int(len(group) * TEST_RATIO))
        sampled = group.sample(n=n_test, random_state=SEED).index.tolist()
        test_idx.extend(sampled)

    test_df  = df.loc[test_idx].copy()
    train_df = df.drop(index=test_idx).copy()

    # Exclude vacant months from TRAINING only
    train_df = train_df[train_df["is_vacant"] == 0].copy()

    feat_cols = get_feature_cols(df)

    print(f"  Train: {len(train_df)} rows | Test: {len(test_df)} rows")
    print(f"  Features: {len(feat_cols)}")
    print(f"  Houses in train: {sorted(train_df['house_id'].unique())}")
    print(f"  Houses in test : {sorted(test_df['house_id'].unique())}")

    return train_df, test_df, feat_cols

# =============================================================================
#  PREPROCESSING: SCALE + IMPUTE
# =============================================================================

def prepare_Xy(df: pd.DataFrame, feat_cols: list,
               scaler: StandardScaler | None = None,
               fit_scaler: bool = False):
    """
    Impute missing values with median, scale features.
    Returns X (numpy), y_kwh, y_amin, fitted scaler.
    """
    X = df[feat_cols].copy()

    # Impute: fill NaN with column median from training data
    if fit_scaler:
        medians = X.median()
        X = X.fillna(medians)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        scaler._medians = medians  # store for test imputation
    else:
        X = X.fillna(scaler._medians)
        X_scaled = scaler.transform(X)

    y_kwh  = df["kwh_total"].values.astype(float)
    y_amin = df["active_min_total"].values.astype(float)

    return X_scaled, y_kwh, y_amin, scaler

# =============================================================================
#  LGBM REGRESSOR (main model for all appliances)
# =============================================================================

def train_lgbm_regressor(X_train, y_train, feature_names: list,
                          n_folds: int = N_CV_FOLDS) -> lgb.LGBMRegressor:
    """
    Train LightGBM with TimeSeriesSplit CV to tune n_estimators.
    """
    best_n = 100
    best_mae = np.inf

    tscv = TimeSeriesSplit(n_splits=n_folds)

    for n_est in [100, 200, 300, 500]:
        maes = []
        for train_idx, val_idx in tscv.split(X_train):
            model = lgb.LGBMRegressor(
                n_estimators   = n_est,
                max_depth      = 5,
                learning_rate  = 0.05,
                num_leaves     = 31,
                min_child_samples = 5,
                subsample      = 0.8,
                colsample_bytree = 0.8,
                random_state   = SEED,
                verbose        = -1,
            )
            model.fit(X_train[train_idx], y_train[train_idx])
            preds = model.predict(X_train[val_idx])
            preds = np.clip(preds, 0, None)
            maes.append(mean_absolute_error(y_train[val_idx], preds))
        avg_mae = np.mean(maes)
        if avg_mae < best_mae:
            best_mae = avg_mae
            best_n   = n_est

    # Train final model on all training data
    final_model = lgb.LGBMRegressor(
        n_estimators     = best_n,
        max_depth        = 5,
        learning_rate    = 0.05,
        num_leaves       = 31,
        min_child_samples= 5,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        random_state     = SEED,
        verbose          = -1,
    )
    final_model.fit(X_train, y_train)
    print(f"  Best n_estimators={best_n} | CV MAE={best_mae:.2f}")
    return final_model

# =============================================================================
#  TWO-STAGE MODEL (washer / dishwasher)
# =============================================================================

def train_two_stage(X_train, y_train_kwh, y_train_amin):
    """
    Stage 1: XGBoost classifier → will device be used this month? (kwh > 0)
    Stage 2: LightGBM regressor → how much? (trained on used months only)
    Returns: (classifier, regressor)
    """
    # Stage 1 — binary classifier
    y_used = (y_train_kwh > 0).astype(int)
    clf = xgb.XGBClassifier(
        n_estimators = 200,
        max_depth    = 4,
        learning_rate= 0.05,
        subsample    = 0.8,
        use_label_encoder=False,
        eval_metric  = "logloss",
        random_state = SEED,
        verbosity    = 0,
    )
    clf.fit(X_train, y_used)
    cv_acc = np.mean([
        (clf.predict(X_train[val]) == y_used[val]).mean()
        for train, val in TimeSeriesSplit(n_splits=N_CV_FOLDS).split(X_train)
    ])
    print(f"  Classifier CV accuracy: {cv_acc:.3f}")

    # Stage 2 — regressor on used months only
    used_mask = y_train_kwh > 0
    if used_mask.sum() < 5:
        print(f"  [WARN] Only {used_mask.sum()} non-zero months for regressor")
    X_used  = X_train[used_mask]
    y_used_kwh = y_train_kwh[used_mask]

    reg = lgb.LGBMRegressor(
        n_estimators     = 200,
        max_depth        = 5,
        learning_rate    = 0.05,
        num_leaves       = 31,
        min_child_samples= max(2, used_mask.sum() // 10),
        random_state     = SEED,
        verbose          = -1,
    )
    reg.fit(X_used, y_used_kwh)
    return clf, reg


def predict_two_stage(clf, reg, X_test):
    """
    If classifier says 0 → predicted_kwh = 0
    If classifier says 1 → use regressor
    """
    will_use = clf.predict(X_test)
    preds = np.zeros(len(X_test))
    if will_use.sum() > 0:
        preds[will_use == 1] = np.clip(
            reg.predict(X_test[will_use == 1]), 0, None
        )
    return preds

# =============================================================================
#  ACTIVE MINUTES FROM KWH (inverse of kWh = amin/60 * wattage/1000)
# =============================================================================

def kwh_to_active_min(kwh: np.ndarray, rated_wattage: float) -> np.ndarray:
    """Convert predicted kWh back to active minutes using rated wattage."""
    if rated_wattage and rated_wattage > 0:
        return (kwh / (rated_wattage / 1000)) * 60
    return np.full(len(kwh), np.nan)

# =============================================================================
#  METRICS
# =============================================================================

def compute_metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # MAPE — avoid division by zero
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 \
           if mask.sum() > 0 else np.nan
    print(f"  {label:<25} MAE={mae:.3f}  RMSE={rmse:.3f}  MAPE={mape:.1f}%")
    return mae, rmse, mape

# =============================================================================
#  FEATURE IMPORTANCE PLOT
# =============================================================================

def save_feature_importance(model, feature_names: list,
                             app_col: str, output_dir: Path):
    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            return

        top_n = min(15, len(feature_names))
        idx   = np.argsort(importances)[::-1][:top_n]
        top_features = [feature_names[i] for i in idx]
        top_values   = [importances[i] for i in idx]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(range(top_n), top_values[::-1],
                       color="steelblue", edgecolor="white")
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(top_features[::-1], fontsize=9)
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Top {top_n} Features — {app_col}")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        out = output_dir / f"feature_importance_{app_col}.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Feature importance saved → {out.name}")
    except Exception as e:
        print(f"  [WARN] Could not save feature importance: {e}")

# =============================================================================
#  MAIN TRAINING LOOP
# =============================================================================

def run_model():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Find all combined CSVs
    combined_files = sorted(PREPROCESSED_DIR.glob("combined_*.csv"))
    if not combined_files:
        print(f"[ERROR] No combined CSVs found in {PREPROCESSED_DIR}")
        print("  Run plegma_preprocessing.py first.")
        return

    appliance_cols = [f.stem.replace("combined_", "") for f in combined_files]
    print(f"\n{'='*70}")
    print(f"  PLEGMA MODEL TRAINING")
    print(f"  Appliances: {appliance_cols}")
    print(f"  Split: {int(TEST_RATIO*100)}% test (random stratified by house)")
    print(f"{'='*70}")

    all_results = []

    for app_col in appliance_cols:
        if app_col.lower() in SKIP_APPLIANCES or app_col in SKIP_APPLIANCES:
            print(f"\n  [SKIP] {app_col} — excluded")
            continue
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {app_col.upper()}")
        print(f"{'='*70}")

        train_df, test_df, feat_cols = load_and_split(app_col)
        if train_df is None or len(train_df) < 5:
            print(f"  [SKIP] Not enough training data")
            continue

        if test_df is None or len(test_df) == 0:
            print(f"  [INFO] No test data (house only appears in training)")

        # Prepare train
        X_train, y_train_kwh, y_train_amin, scaler = prepare_Xy(
            train_df, feat_cols, fit_scaler=True
        )

        is_two_stage = app_col.lower() in TWO_STAGE_APPLIANCES

        # --- TRAIN ---
        if is_two_stage:
            print(f"\n  Training TWO-STAGE model (classifier + regressor)...")
            clf, reg = train_two_stage(X_train, y_train_kwh, y_train_amin)
            main_model = reg  # for feature importance
        else:
            print(f"\n  Training LightGBM regressor...")
            main_model = train_lgbm_regressor(X_train, y_train_kwh, feat_cols)

        # --- TRAIN SET METRICS ---
        print(f"\n  Train set metrics:")
        if is_two_stage:
            train_preds_kwh = predict_two_stage(clf, reg, X_train)
        else:
            train_preds_kwh = np.clip(main_model.predict(X_train), 0, None)
        compute_metrics(y_train_kwh, train_preds_kwh, label="kWh (train)")

        # --- TEST ---
        if test_df is not None and len(test_df) > 0:
            X_test, y_test_kwh, y_test_amin, _ = prepare_Xy(
                test_df, feat_cols, scaler=scaler, fit_scaler=False
            )

            if is_two_stage:
                test_preds_kwh = predict_two_stage(clf, reg, X_test)
            else:
                test_preds_kwh = np.clip(main_model.predict(X_test), 0, None)

            print(f"\n  Test set metrics:")
            mae, rmse, mape = compute_metrics(y_test_kwh, test_preds_kwh, label="kWh (test)")

            # Predict active minutes from kWh using rated wattage per row
            if "rated_wattage" in test_df.columns:
                test_preds_amin = np.array([
                    kwh_to_active_min(np.array([p]), w)[0]
                    for p, w in zip(test_preds_kwh, test_df["rated_wattage"].values)
                ])
            else:
                test_preds_amin = np.full(len(test_preds_kwh), np.nan)

            # Compute per-row MAPE
            row_mape = np.where(
                y_test_kwh > 0,
                np.abs((y_test_kwh - test_preds_kwh) / y_test_kwh) * 100,
                np.nan
            )

            # Build results dataframe
            result_df = test_df[["house_id","appliance","yearmonth",
                                  "is_vacant"]].copy()
            result_df["yearmonth"]         = result_df["yearmonth"].astype(str)
            result_df["predicted_month"]   = result_df["yearmonth"].apply(
                lambda x: str(pd.Period(x, freq="M")) if not isinstance(x, str) else x
            )
            result_df["actual_kwh"]        = y_test_kwh
            result_df["predicted_kwh"]     = test_preds_kwh.round(4)
            result_df["actual_active_min"] = y_test_amin
            result_df["predicted_active_min"] = np.round(test_preds_amin, 1)
            result_df["mape_pct"]          = np.round(row_mape, 1)
            result_df["mae_kwh"]           = mae
            result_df["rmse_kwh"]          = rmse
            result_df["overall_mape_pct"]  = round(mape, 1)

            # Per-house breakdown
            print(f"\n  Per-house test breakdown:")
            print(f"  {'House':<12} {'Month':<10} {'Actual_kWh':>11} "
                  f"{'Pred_kWh':>10} {'MAPE%':>7} {'Vacant':>7}")
            print(f"  {'-'*12} {'-'*10} {'-'*11} {'-'*10} {'-'*7} {'-'*7}")
            for _, r in result_df.iterrows():
                v = "YES" if r["is_vacant"] == 1 else ""
                print(f"  {str(r['house_id']):<12} {str(r['predicted_month']):<10} "
                      f"{r['actual_kwh']:>11.3f} {r['predicted_kwh']:>10.3f} "
                      f"{str(r['mape_pct']):>7} {v:>7}")

            # Save predictions
            pred_path = OUTPUT_DIR / f"predictions_{app_col}.csv"
            result_df.to_csv(pred_path, index=False)
            print(f"\n  Predictions saved → {pred_path.name}")

            all_results.append({
                "appliance"    : app_col,
                "n_train"      : len(train_df),
                "n_test"       : len(test_df),
                "mae_kwh"      : round(mae, 4),
                "rmse_kwh"     : round(rmse, 4),
                "mape_pct"     : round(mape, 1),
            })

        # --- FEATURE IMPORTANCE ---
        save_feature_importance(main_model, feat_cols, app_col, OUTPUT_DIR)

        # --- SAVE MODEL ---
        model_bundle = {
            "app_col"   : app_col,
            "feat_cols" : feat_cols,
            "scaler"    : scaler,
            "is_two_stage": is_two_stage,
        }
        if is_two_stage:
            model_bundle["classifier"] = clf
            model_bundle["regressor"]  = reg
        else:
            model_bundle["model"] = main_model

        model_path = MODELS_DIR / f"model_{app_col}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model_bundle, f)
        scaler_path = MODELS_DIR / f"scaler_{app_col}.pkl"
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        print(f"  Model saved → {model_path.name}")

    # --- OVERALL SUMMARY ---
    if all_results:
        print(f"\n\n{'='*70}")
        print(f"  OVERALL RESULTS SUMMARY")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<25} {'Train':>6} {'Test':>6} "
              f"{'MAE_kWh':>9} {'RMSE_kWh':>10} {'MAPE%':>7}")
        print(f"  {'-'*25} {'-'*6} {'-'*6} {'-'*9} {'-'*10} {'-'*7}")
        for r in all_results:
            print(f"  {r['appliance']:<25} {r['n_train']:>6} {r['n_test']:>6} "
                  f"{r['mae_kwh']:>9.3f} {r['rmse_kwh']:>10.3f} {r['mape_pct']:>6.1f}%")

        summary_df = pd.DataFrame(all_results)
        summary_df.to_csv(OUTPUT_DIR / "model_summary.csv", index=False)
        print(f"\n  Summary saved → model_results/model_summary.csv")

    print(f"\n  All outputs in: {OUTPUT_DIR.resolve()}")
    print(f"\n{'='*70}")
    print(f"  TRAINING COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_model()
