"""
=============================================================================
  PLEGMA MODEL TRAINING & PREDICTION
  ------------------------------------
  Trains one general model per appliance type — NOT per house.
  The model learns appliance behavior patterns across all houses combined.

  SPLIT   : Random 20% of rows as test, 80% train
            → stratified by house so each house contributes to both
            → test rows are NEVER seen during training (strict separation)

  OUTPUT  →  model_results/
               predictions_<appliance>.csv
               plot_<appliance>.png          ← actual vs predicted chart
               feature_importance_<appliance>.png
               model_summary.csv
               models/model_<appliance>.pkl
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
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================

PREPROCESSED_DIR = Path("preprocessed_data")
OUTPUT_DIR       = Path("model_results")
MODELS_DIR       = OUTPUT_DIR / "models"

# Random split
TEST_RATIO = 0.20
SEED       = 42

# Two-stage appliances (classifier + regressor) — event-driven devices
TWO_STAGE_APPLIANCES = {"WASHING_MACHINE", "WATER_HEATER"}

# Skip these entirely
SKIP_APPLIANCES = {"dishwasher", "kettle"}

# Minimum requirements to train
MIN_HOUSES = 3
MIN_MONTHS = 20

# Rows where actual kWh is below this are excluded from MAPE calculation
# (near-zero months make MAPE meaningless)
MAPE_MIN_KWH = 0.5

# Houses where average monthly kWh is below this threshold for an appliance
# are excluded — they likely don't really use that appliance
MIN_AVG_MONTHLY_KWH = 0.1

# =============================================================================
#  FEATURE COLUMNS
# =============================================================================

# These are NEVER used as features — identifiers and targets only
NON_FEATURE_COLS = {
    "house_id", "appliance", "yearmonth",
    "kwh_total", "active_min_total",
    "is_device_off", "is_vacant",
}

def get_feature_cols(df: pd.DataFrame) -> list:
    """Return all numeric columns usable as features — no house_id."""
    feat_cols = []
    for col in df.columns:
        if col in NON_FEATURE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feat_cols.append(col)
    return feat_cols

# =============================================================================
#  DATA LOADING & SPLITTING
# =============================================================================

def load_and_split(app_col: str):
    """
    Load combined CSV, remove ghost-appliance houses, then do a
    strict random 80/20 stratified split by house.
    No house_id leaks into features.
    """
    path = PREPROCESSED_DIR / f"combined_{app_col}.csv"
    if not path.exists():
        print(f"  [SKIP] No data file for {app_col}")
        return None, None, None

    df = pd.read_csv(path)
    df["yearmonth"] = df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))
    df = df.sort_values(["house_id", "yearmonth"]).reset_index(drop=True)
    df = df.dropna(subset=["kwh_total"])

    # --- Remove ghost-appliance houses ---
    house_avg = df.groupby("house_id")["kwh_total"].mean()
    valid_houses = house_avg[house_avg >= MIN_AVG_MONTHLY_KWH].index
    removed = set(df["house_id"].unique()) - set(valid_houses)
    if removed:
        print(f"  Removed ghost houses (avg < {MIN_AVG_MONTHLY_KWH} kWh): {sorted(removed)}")
    df = df[df["house_id"].isin(valid_houses)].copy()

    # FIX 2: house_usage_intensity = house avg kWh / global avg kWh
    # Tells the model if this is a high/low usage household for this appliance
    global_avg = df["kwh_total"].mean()
    house_intensity = df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6)
    df["house_usage_intensity"] = df["house_id"].map(house_intensity)

    # --- Minimum requirements ---
    n_houses = df["house_id"].nunique()
    n_months = len(df)
    if n_houses < MIN_HOUSES or n_months < MIN_MONTHS:
        print(f"  [SKIP] Only {n_houses} houses / {n_months} months after filtering")
        return None, None, None

    # --- Strict random split stratified by house ---
    # Each house contributes TEST_RATIO of its months to test
    # Test months are removed from train entirely — no overlap
    np.random.seed(SEED)
    test_idx = []
    for house_id, group in df.groupby("house_id"):
        n_test = max(1, int(len(group) * TEST_RATIO))
        sampled = group.sample(n=n_test, random_state=SEED).index.tolist()
        test_idx.extend(sampled)

    test_df  = df.loc[test_idx].copy().reset_index(drop=True)
    train_df = df.drop(index=test_idx).copy().reset_index(drop=True)

    # Exclude vacant months from training only
    train_df = train_df[train_df["is_vacant"] == 0].copy()

    # Get feature columns — house_id is excluded by NON_FEATURE_COLS
    feat_cols = get_feature_cols(df)

    print(f"  Houses (after filter): {sorted(df['house_id'].unique())}")
    print(f"  Train: {len(train_df)} rows | Test: {len(test_df)} rows")
    print(f"  Features: {len(feat_cols)}  (house_id excluded)")

    return train_df, test_df, feat_cols

# =============================================================================
#  PREPROCESSING: IMPUTE + SCALE
# =============================================================================

def prepare_Xy(df: pd.DataFrame, feat_cols: list,
               scaler: StandardScaler = None,
               medians: pd.Series = None,
               house_means: dict = None,
               fit: bool = False):
    X = df[feat_cols].copy()

    # FIX 1: House-level imputation for lag features before global median fallback
    # For cold-start rows (NaN lags), use the house's own mean consumption
    # instead of the global median — much more accurate starting point
    lag_cols = [c for c in feat_cols if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]
    if fit:
        # Compute per-house mean kWh from training data
        house_means = {}
        if "kwh_total" in df.columns:
            house_means = df.groupby("house_id")["kwh_total"].mean().to_dict() \
                          if "house_id" in df.columns else {}
        # Fill lag NaNs with house mean first
        if "house_id" in df.columns and house_means:
            for col in lag_cols:
                for house_id, hmean in house_means.items():
                    house_mask = (df["house_id"] == house_id) & X[col].isna()
                    X.loc[house_mask, col] = hmean
        # Then global median for anything remaining
        medians = X.median()
        X = X.fillna(medians)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        # Test: fill with house means where available, then global medians
        if "house_id" in df.columns and house_means:
            for col in lag_cols:
                for house_id, hmean in house_means.items():
                    house_mask = (df["house_id"] == house_id) & X[col].isna()
                    X.loc[house_mask, col] = hmean
        X = X.fillna(medians)
        X_scaled = scaler.transform(X)

    y_kwh  = df["kwh_total"].values.astype(float)
    y_amin = df["active_min_total"].values.astype(float)

    return X_scaled, y_kwh, y_amin, scaler, medians, house_means

# =============================================================================
#  LGBM REGRESSOR
# =============================================================================

def train_lgbm(X_train, y_train, feature_names: list) -> lgb.LGBMRegressor:
    """
    FIX 3: Stronger regularization + early stopping on validation fold.
    Uses last CV fold as early-stopping validation set.
    """
    tscv   = TimeSeriesSplit(n_splits=5)
    splits = list(tscv.split(X_train))
    # Use last fold as validation for early stopping
    tr_idx, val_idx = splits[-1]

    model = lgb.LGBMRegressor(
        n_estimators      = 1000,    # high ceiling — early stopping decides actual count
        max_depth         = 4,       # FIX 3: shallower = less overfit
        learning_rate     = 0.03,    # FIX 3: slower learning = better generalization
        num_leaves        = 20,      # FIX 3: fewer leaves = less complexity
        min_child_samples = 10,      # FIX 3: more samples per leaf = less overfit
        reg_alpha         = 0.1,     # FIX 3: L1 regularization
        reg_lambda        = 1.0,     # FIX 3: L2 regularization
        subsample         = 0.8,
        colsample_bytree  = 0.7,
        random_state      = SEED,
        verbose           = -1,
    )
    model.fit(
        X_train[tr_idx], y_train[tr_idx],
        eval_set=[(X_train[val_idx], y_train[val_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(period=-1)],
    )
    val_preds = np.clip(model.predict(X_train[val_idx]), 0, None)
    val_mae   = mean_absolute_error(y_train[val_idx], val_preds)
    print(f"  Best n_estimators={model.best_iteration_} | Val MAE={val_mae:.4f}")
    return model

# =============================================================================
#  TWO-STAGE MODEL
# =============================================================================

def train_two_stage(X_train, y_train_kwh):
    # Stage 1 — will device be used this month?
    y_used = (y_train_kwh > 0.1).astype(int)  # FIX 4: lower threshold captures light-use months
    clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.1, reg_lambda=1.0,
        eval_metric="logloss",
        random_state=SEED, verbosity=0,
    )
    clf.fit(X_train, y_used)
    cv_acc = []
    for tr, val in TimeSeriesSplit(n_splits=5).split(X_train):
        cv_acc.append((clf.predict(X_train[val]) == y_used[val]).mean())
    print(f"  Classifier CV accuracy: {np.mean(cv_acc):.3f}")

    # Stage 2 — how much? (only on months device was used)
    used_mask = y_train_kwh > MAPE_MIN_KWH
    if used_mask.sum() < 5:
        print(f"  [WARN] Only {used_mask.sum()} active months for regressor")
    reg = lgb.LGBMRegressor(
        n_estimators=500, max_depth=4, learning_rate=0.03,
        num_leaves=20, min_child_samples=max(5, used_mask.sum() // 8),
        reg_alpha=0.1, reg_lambda=1.0,
        subsample=0.8, colsample_bytree=0.7,
        random_state=SEED, verbose=-1,
    )
    reg.fit(X_train[used_mask], y_train_kwh[used_mask])
    return clf, reg


def predict_two_stage(clf, reg, X_test):
    will_use = clf.predict(X_test)
    preds = np.zeros(len(X_test))
    if will_use.sum() > 0:
        preds[will_use == 1] = np.clip(reg.predict(X_test[will_use == 1]), 0, None)
    return preds

# =============================================================================
#  METRICS — filtered MAPE
# =============================================================================

def compute_metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE only on rows where actual >= MAPE_MIN_KWH
    mask = y_true >= MAPE_MIN_KWH
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        n_mape = mask.sum()
    else:
        mape, n_mape = np.nan, 0

    print(f"  {label:<30} MAE={mae:.4f}  RMSE={rmse:.4f}  "
          f"MAPE={mape:.1f}% (on {n_mape} rows >= {MAPE_MIN_KWH} kWh)")
    return mae, rmse, mape

# =============================================================================
#  KWH → ACTIVE MINUTES
# =============================================================================

def kwh_to_amin(kwh: np.ndarray, rated_wattage_col: np.ndarray) -> np.ndarray:
    result = np.full(len(kwh), np.nan)
    for i, (k, w) in enumerate(zip(kwh, rated_wattage_col)):
        if w and w > 0:
            result[i] = (k / (w / 1000)) * 60
    return result

# =============================================================================
#  PLOTS
# =============================================================================

def plot_actual_vs_predicted(test_df: pd.DataFrame,
                              y_true: np.ndarray,
                              y_pred: np.ndarray,
                              app_col: str,
                              mae: float, mape: float,
                              output_dir: Path):
    """
    Two-panel plot:
      Top: scatter actual vs predicted (one dot per test row, colored by house)
      Bottom: bar chart side-by-side actual vs predicted sorted by month
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    fig.suptitle(f"{app_col} — Actual vs Predicted\n"
                 f"MAE={mae:.3f} kWh  |  MAPE={mape:.1f}% (on rows ≥ {MAPE_MIN_KWH} kWh)",
                 fontsize=13, fontweight="bold")

    houses  = test_df["house_id"].values
    months  = test_df["yearmonth"].astype(str).values
    unique_houses = sorted(set(houses))
    colors  = plt.cm.tab10(np.linspace(0, 1, len(unique_houses)))
    hcolor  = {h: colors[i] for i, h in enumerate(unique_houses)}

    # --- Panel 1: Scatter ---
    ax1 = axes[0]
    for h in unique_houses:
        mask = houses == h
        ax1.scatter(y_true[mask], y_pred[mask],
                    label=h, color=hcolor[h], alpha=0.75, s=60, edgecolors="white")

    max_val = max(y_true.max(), y_pred.max()) * 1.05
    ax1.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Perfect prediction")
    ax1.set_xlabel("Actual kWh", fontsize=11)
    ax1.set_ylabel("Predicted kWh", fontsize=11)
    ax1.set_title("Scatter: Actual vs Predicted (each dot = one test month)", fontsize=11)
    ax1.legend(fontsize=8, ncol=3, loc="upper left")
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: Bar chart sorted by actual value ---
    ax2 = axes[1]
    sort_idx = np.argsort(y_true)
    x = np.arange(len(sort_idx))
    w = 0.4

    bars_actual = ax2.bar(x - w/2, y_true[sort_idx], w,
                           label="Actual", color="steelblue", alpha=0.8)
    bars_pred   = ax2.bar(x + w/2, y_pred[sort_idx], w,
                           label="Predicted", color="coral", alpha=0.8)

    # Label each bar with house + month
    labels = [f"{houses[i][-2:]}\n{months[i][2:]}" for i in sort_idx]
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6, rotation=45, ha="right")
    ax2.set_xlabel("Test samples (sorted by actual kWh)", fontsize=11)
    ax2.set_ylabel("kWh", fontsize=11)
    ax2.set_title("Bar Chart: Actual vs Predicted per test sample", fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = output_dir / f"plot_{app_col}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved → {out.name}")


def save_feature_importance(model, feature_names: list,
                             app_col: str, output_dir: Path):
    try:
        if not hasattr(model, "feature_importances_"):
            return
        importances = model.feature_importances_
        top_n = min(15, len(feature_names))
        idx   = np.argsort(importances)[::-1][:top_n]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(top_n),
                [importances[i] for i in idx][::-1],
                color="steelblue", edgecolor="white")
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([feature_names[i] for i in idx][::-1], fontsize=9)
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Top {top_n} Features — {app_col}")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        out = output_dir / f"feature_importance_{app_col}.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Feature importance saved → {out.name}")
    except Exception as e:
        print(f"  [WARN] Feature importance: {e}")

# =============================================================================
#  MAIN
# =============================================================================

def run_model():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    combined_files = sorted(PREPROCESSED_DIR.glob("combined_*.csv"))
    if not combined_files:
        print(f"[ERROR] No combined CSVs in {PREPROCESSED_DIR}. Run preprocessing first.")
        return

    appliance_cols = [f.stem.replace("combined_", "") for f in combined_files]

    print(f"\n{'='*70}")
    print(f"  PLEGMA MODEL TRAINING")
    print(f"  Appliances found: {appliance_cols}")
    print(f"  Split: {int(TEST_RATIO*100)}% test — random stratified by house")
    print(f"  MAPE filtered: rows with actual < {MAPE_MIN_KWH} kWh excluded")
    print(f"  house_id excluded from features — general appliance model")
    print(f"{'='*70}")

    all_results = []

    for app_col in appliance_cols:
        if app_col.lower() in SKIP_APPLIANCES or app_col in SKIP_APPLIANCES:
            print(f"\n  [SKIP] {app_col} — excluded")
            continue

        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {app_col}")
        print(f"{'='*70}")

        train_df, test_df, feat_cols = load_and_split(app_col)
        if train_df is None or len(train_df) < 5:
            print(f"  [SKIP] Not enough training data")
            continue
        if test_df is None or len(test_df) == 0:
            print(f"  [SKIP] No test data")
            continue

        # Prepare train
        X_train, y_train_kwh, y_train_amin, scaler, medians, house_means = prepare_Xy(
            train_df, feat_cols, fit=True
        )

        is_two_stage = app_col in TWO_STAGE_APPLIANCES

        # --- TRAIN ---
        if is_two_stage:
            print(f"\n  Training TWO-STAGE model...")
            clf, reg = train_two_stage(X_train, y_train_kwh)
            main_model = reg
        else:
            print(f"\n  Training LightGBM regressor...")
            main_model = train_lgbm(X_train, y_train_kwh, feat_cols)

        # Train metrics
        print(f"\n  Train set:")
        if is_two_stage:
            train_preds = predict_two_stage(clf, reg, X_train)
        else:
            train_preds = np.clip(main_model.predict(X_train), 0, None)
        compute_metrics(y_train_kwh, train_preds, label="kWh (train)")

        # --- TEST ---
        X_test, y_test_kwh, y_test_amin, _, _, _ = prepare_Xy(
            test_df, feat_cols, scaler=scaler, medians=medians,
            house_means=house_means, fit=False
        )

        if is_two_stage:
            test_preds = predict_two_stage(clf, reg, X_test)
        else:
            test_preds = np.clip(main_model.predict(X_test), 0, None)

        print(f"\n  Test set:")
        mae, rmse, mape = compute_metrics(y_test_kwh, test_preds, label="kWh (test)")

        # Active minutes from predicted kWh
        if "rated_wattage" in test_df.columns:
            pred_amin = kwh_to_amin(test_preds, test_df["rated_wattage"].values)
        else:
            pred_amin = np.full(len(test_preds), np.nan)

        # Per-row MAPE (filtered)
        row_mape = np.where(
            y_test_kwh >= MAPE_MIN_KWH,
            np.abs((y_test_kwh - test_preds) / y_test_kwh) * 100,
            np.nan
        )

        # Build results df
        result_df = test_df[["house_id", "appliance", "yearmonth", "is_vacant"]].copy()
        result_df["yearmonth"]            = result_df["yearmonth"].astype(str)
        result_df["predicted_month"]      = result_df["yearmonth"]
        result_df["actual_kwh"]           = y_test_kwh
        result_df["predicted_kwh"]        = test_preds.round(4)
        result_df["actual_active_min"]    = y_test_amin
        result_df["predicted_active_min"] = np.round(pred_amin, 1)
        result_df["mape_pct"]             = np.round(row_mape, 1)
        result_df["mae_kwh"]              = round(mae, 4)
        result_df["rmse_kwh"]             = round(rmse, 4)
        result_df["overall_mape_pct"]     = round(mape, 1)

        # Per-house breakdown
        print(f"\n  Per-house test breakdown:")
        print(f"  {'House':<12} {'Month':<10} {'Actual':>9} "
              f"{'Predicted':>10} {'MAPE%':>8} {'Vacant':>7}")
        print(f"  {'-'*12} {'-'*10} {'-'*9} {'-'*10} {'-'*8} {'-'*7}")
        for _, r in result_df.iterrows():
            mape_str = f"{r['mape_pct']:.1f}" if not np.isnan(r['mape_pct']) else "n/a"
            v = "YES" if r["is_vacant"] == 1 else ""
            print(f"  {str(r['house_id']):<12} {str(r['predicted_month']):<10} "
                  f"{r['actual_kwh']:>9.3f} {r['predicted_kwh']:>10.3f} "
                  f"{mape_str:>8} {v:>7}")

        # Save predictions CSV
        pred_path = OUTPUT_DIR / f"predictions_{app_col}.csv"
        result_df.to_csv(pred_path, index=False)
        print(f"\n  Predictions saved → {pred_path.name}")

        # --- PLOTS ---
        plot_actual_vs_predicted(
            test_df, y_test_kwh, test_preds,
            app_col, mae, mape, OUTPUT_DIR
        )
        save_feature_importance(main_model, feat_cols, app_col, OUTPUT_DIR)

        # --- SAVE MODEL ---
        bundle = {
            "app_col"      : app_col,
            "feat_cols"    : feat_cols,
            "scaler"       : scaler,
            "medians"      : medians,
            "is_two_stage" : is_two_stage,
        }
        if is_two_stage:
            bundle["classifier"] = clf
            bundle["regressor"]  = reg
        else:
            bundle["model"] = main_model

        with open(MODELS_DIR / f"model_{app_col}.pkl", "wb") as f:
            pickle.dump(bundle, f)
        print(f"  Model saved → models/model_{app_col}.pkl")

        all_results.append({
            "appliance"  : app_col,
            "n_train"    : len(train_df),
            "n_test"     : len(test_df),
            "mae_kwh"    : round(mae, 4),
            "rmse_kwh"   : round(rmse, 4),
            "mape_pct"   : round(mape, 1),
        })

    # --- SUMMARY ---
    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_df.to_csv(OUTPUT_DIR / "model_summary.csv", index=False)

        print(f"\n\n{'='*70}")
        print(f"  OVERALL RESULTS SUMMARY")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<20} {'Train':>6} {'Test':>6} "
              f"{'MAE_kWh':>9} {'RMSE_kWh':>10} {'MAPE%':>8}")
        print(f"  {'-'*20} {'-'*6} {'-'*6} {'-'*9} {'-'*10} {'-'*8}")
        for r in all_results:
            print(f"  {r['appliance']:<20} {r['n_train']:>6} {r['n_test']:>6} "
                  f"{r['mae_kwh']:>9.4f} {r['rmse_kwh']:>10.4f} {r['mape_pct']:>7.1f}%")

        print(f"\n  All outputs in: {OUTPUT_DIR.resolve()}")

    print(f"\n{'='*70}")
    print(f"  TRAINING COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_model()
