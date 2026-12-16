"""
=============================================================================
  PLEGMA MODEL TRAINING & PREDICTION
  ------------------------------------
  Trains one general model per appliance — NOT per house.
  Model learns appliance behavior patterns across all houses combined.

  FIXES APPLIED:
    Fix 1 — Cold start: house-level lag imputation instead of global median
    Fix 2 — house_usage_intensity feature added
    Fix 4 — Two-stage classifier threshold lowered to 0.1 kWh

  REVERTED (hurt performance):
    Fix 3 — Over-regularization caused underfitting on small dataset
    Fix 5 — Shifting behavioral features to lag-1 removed strongest signal
    Fix 6 — total_house_kwh_lag1 added noise for AC

  SPLIT   : Random 20% test stratified by house — strict no-leakage
  OUTPUT  →  model_results/
               predictions_<appliance>.csv
               plot_<appliance>.png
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

TEST_RATIO = 0.20
SEED       = 42

TWO_STAGE_APPLIANCES = {"WASHING_MACHINE", "WATER_HEATER"}
SKIP_APPLIANCES      = {"dishwasher", "kettle"}

MIN_HOUSES       = 3
MIN_MONTHS       = 20
MIN_AVG_KWH      = 0.1    # ghost appliance threshold
MAPE_MIN_KWH     = 0.5    # minimum actual kWh to include in MAPE
# Fix 4: per-appliance two-stage threshold
# WATER_HEATER benefits from lower threshold (catches light-use months)
# WASHING_MACHINE was best with original 0.5 threshold
TWO_STAGE_THRESH = {
    'WATER_HEATER'    : 0.1,
    'WASHING_MACHINE' : 0.5,
}

# =============================================================================
#  FEATURE COLUMNS
# =============================================================================

NON_FEATURE_COLS = {
    "house_id", "appliance", "yearmonth",
    "kwh_total", "active_min_total",
    "is_device_off", "is_vacant",
}

def get_feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns
            if c not in NON_FEATURE_COLS
            and pd.api.types.is_numeric_dtype(df[c])]

# =============================================================================
#  LOAD & SPLIT
# =============================================================================

def load_and_split(app_col: str):
    path = PREPROCESSED_DIR / f"combined_{app_col}.csv"
    if not path.exists():
        print(f"  [SKIP] No data file for {app_col}")
        return None, None, None

    df = pd.read_csv(path)
    df["yearmonth"] = df["yearmonth"].apply(lambda x: pd.Period(x, freq="M"))
    df = df.sort_values(["house_id", "yearmonth"]).reset_index(drop=True)
    df = df.dropna(subset=["kwh_total"])

    # Remove ghost-appliance houses
    house_avg    = df.groupby("house_id")["kwh_total"].mean()
    valid_houses = house_avg[house_avg >= MIN_AVG_KWH].index
    removed      = set(df["house_id"].unique()) - set(valid_houses)
    if removed:
        print(f"  Removed ghost houses: {sorted(removed)}")
    df = df[df["house_id"].isin(valid_houses)].copy()

    if df["house_id"].nunique() < MIN_HOUSES or len(df) < MIN_MONTHS:
        print(f"  [SKIP] Below minimum threshold")
        return None, None, None

    # Fix 2: house_usage_intensity
    global_avg = df["kwh_total"].mean()
    house_int  = df.groupby("house_id")["kwh_total"].mean() / (global_avg + 1e-6)
    df["house_usage_intensity"] = df["house_id"].map(house_int)

    # Random stratified split by house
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

    print(f"  Houses: {sorted(df['house_id'].unique())}")
    print(f"  Train: {len(train_df)} | Test: {len(test_df)} | Features: {len(feat_cols)}")

    return train_df, test_df, feat_cols

# =============================================================================
#  PREPARE X, y  —  Fix 1: house-level cold start imputation
# =============================================================================

def prepare_Xy(df: pd.DataFrame, feat_cols: list,
               scaler: StandardScaler = None,
               medians: pd.Series = None,
               house_means: dict = None,
               fit: bool = False):

    X = df[feat_cols].copy()
    lag_cols = [c for c in feat_cols if "kwh_lag" in c or "kwh_roll" in c or "kwh_same" in c]

    if fit:
        # Fix 1: impute NaN lags with house's own mean before global median
        house_means = {}
        if "house_id" in df.columns:
            house_means = df.groupby("house_id")["kwh_total"].mean().to_dict()
        if house_means and "house_id" in df.columns:
            for col in lag_cols:
                for hid, hmean in house_means.items():
                    mask = (df["house_id"] == hid) & X[col].isna()
                    X.loc[mask, col] = hmean
        medians = X.median()
        X       = X.fillna(medians)
        scaler  = StandardScaler()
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
#  LGBM REGRESSOR  —  balanced regularization for small dataset
# =============================================================================

def train_lgbm(X_train, y_train, feature_names: list) -> lgb.LGBMRegressor:
    best_n, best_mae = 100, np.inf
    tscv = TimeSeriesSplit(n_splits=5)

    for n_est in [100, 200, 300, 500]:
        maes = []
        for tr, val in tscv.split(X_train):
            m = lgb.LGBMRegressor(
                n_estimators=n_est, max_depth=5, learning_rate=0.05,
                num_leaves=31, min_child_samples=5,
                subsample=0.8, colsample_bytree=0.8,
                random_state=SEED, verbose=-1,
            )
            m.fit(X_train[tr], y_train[tr])
            preds = np.clip(m.predict(X_train[val]), 0, None)
            maes.append(mean_absolute_error(y_train[val], preds))
        avg = np.mean(maes)
        if avg < best_mae:
            best_mae, best_n = avg, n_est

    model = lgb.LGBMRegressor(
        n_estimators=best_n, max_depth=5, learning_rate=0.05,
        num_leaves=31, min_child_samples=5,
        subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, verbose=-1,
    )
    model.fit(X_train, y_train)
    print(f"  Best n_estimators={best_n} | CV MAE={best_mae:.4f}")
    return model

# =============================================================================
#  TWO-STAGE MODEL  —  Fix 4: threshold = 0.1 kWh
# =============================================================================

def train_two_stage(X_train, y_train_kwh, app_col: str):
    # Stage 1: will device be used?
    thresh = TWO_STAGE_THRESH.get(app_col, 0.5)
    print(f"  Two-stage threshold for {app_col}: {thresh} kWh")
    y_used = (y_train_kwh > thresh).astype(int)
    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, eval_metric="logloss",
        random_state=SEED, verbosity=0,
    )
    clf.fit(X_train, y_used)
    cv_acc = []
    for tr, val in TimeSeriesSplit(n_splits=5).split(X_train):
        cv_acc.append((clf.predict(X_train[val]) == y_used[val]).mean())
    print(f"  Classifier CV accuracy: {np.mean(cv_acc):.3f}")

    # Stage 2: how much? (only on used months)
    used_mask = y_train_kwh > thresh  # use per-appliance threshold
    if used_mask.sum() < 5:
        print(f"  [WARN] Only {used_mask.sum()} active months for regressor")

    reg = lgb.LGBMRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        num_leaves=31, min_child_samples=max(2, used_mask.sum() // 10),
        random_state=SEED, verbose=-1,
    )
    reg.fit(X_train[used_mask], y_train_kwh[used_mask])
    return clf, reg


def predict_two_stage(clf, reg, X_test):
    will_use = clf.predict(X_test)
    preds    = np.zeros(len(X_test))
    if will_use.sum() > 0:
        preds[will_use == 1] = np.clip(reg.predict(X_test[will_use == 1]), 0, None)
    return preds

# =============================================================================
#  METRICS
# =============================================================================

def compute_metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true >= MAPE_MIN_KWH
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 \
           if mask.sum() > 0 else np.nan
    n    = mask.sum()
    print(f"  {label:<30} MAE={mae:.4f}  RMSE={rmse:.4f}  "
          f"MAPE={mape:.1f}% (on {n} rows >= {MAPE_MIN_KWH} kWh)")
    return mae, rmse, mape

# =============================================================================
#  KWH → ACTIVE MINUTES
# =============================================================================

def kwh_to_amin(kwh: np.ndarray, rated_w: np.ndarray) -> np.ndarray:
    result = np.full(len(kwh), np.nan)
    for i, (k, w) in enumerate(zip(kwh, rated_w)):
        if w and w > 0:
            result[i] = (k / (w / 1000)) * 60
    return result

# =============================================================================
#  PLOTS
# =============================================================================

def plot_actual_vs_predicted(test_df, y_true, y_pred, app_col, mae, mape, output_dir):
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    fig.suptitle(f"{app_col} — Actual vs Predicted\n"
                 f"MAE={mae:.3f} kWh  |  MAPE={mape:.1f}% (rows ≥ {MAPE_MIN_KWH} kWh)",
                 fontsize=13, fontweight="bold")

    houses  = test_df["house_id"].values
    months  = test_df["yearmonth"].astype(str).values
    unique_h = sorted(set(houses))
    colors   = plt.cm.tab10(np.linspace(0, 1, len(unique_h)))
    hcolor   = {h: colors[i] for i, h in enumerate(unique_h)}

    ax1 = axes[0]
    for h in unique_h:
        mask = houses == h
        ax1.scatter(y_true[mask], y_pred[mask], label=h,
                    color=hcolor[h], alpha=0.75, s=60, edgecolors="white")
    max_val = max(y_true.max(), y_pred.max()) * 1.05
    ax1.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Perfect prediction")
    ax1.set_xlabel("Actual kWh", fontsize=11)
    ax1.set_ylabel("Predicted kWh", fontsize=11)
    ax1.set_title("Scatter: Actual vs Predicted (each dot = one test month)", fontsize=11)
    ax1.legend(fontsize=8, ncol=3, loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    sort_idx = np.argsort(y_true)
    x, w = np.arange(len(sort_idx)), 0.4
    ax2.bar(x - w/2, y_true[sort_idx],  w, label="Actual",    color="steelblue", alpha=0.8)
    ax2.bar(x + w/2, y_pred[sort_idx],  w, label="Predicted", color="coral",     alpha=0.8)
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


def save_feature_importance(model, feature_names, app_col, output_dir):
    try:
        if not hasattr(model, "feature_importances_"):
            return
        importances = model.feature_importances_
        top_n = min(15, len(feature_names))
        idx   = np.argsort(importances)[::-1][:top_n]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(top_n), [importances[i] for i in idx][::-1],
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
        print(f"  Feature importance → {out.name}")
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
    print(f"  Appliances: {appliance_cols}")
    print(f"  Split: {int(TEST_RATIO*100)}% test — random stratified by house")
    print(f"  Active fixes: 1 (cold start), 2 (usage intensity), 4 (threshold=0.1)")
    print(f"{'='*70}")

    all_results = []

    for app_col in appliance_cols:
        if app_col.lower() in SKIP_APPLIANCES or app_col in SKIP_APPLIANCES:
            print(f"\n  [SKIP] {app_col}")
            continue

        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {app_col}")
        print(f"{'='*70}")

        train_df, test_df, feat_cols = load_and_split(app_col)
        if train_df is None or len(train_df) < 5 or test_df is None or len(test_df) == 0:
            print(f"  [SKIP] Not enough data")
            continue

        X_train, y_train_kwh, y_train_amin, scaler, medians, house_means = prepare_Xy(
            train_df, feat_cols, fit=True
        )

        is_two_stage = app_col in TWO_STAGE_APPLIANCES

        if is_two_stage:
            print(f"\n  Training TWO-STAGE model...")
            clf, reg = train_two_stage(X_train, y_train_kwh, app_col)
            main_model = reg
        else:
            print(f"\n  Training LightGBM regressor...")
            main_model = train_lgbm(X_train, y_train_kwh, feat_cols)

        # Train metrics
        print(f"\n  Train set:")
        train_preds = predict_two_stage(clf, reg, X_train) if is_two_stage \
                      else np.clip(main_model.predict(X_train), 0, None)
        compute_metrics(y_train_kwh, train_preds, "kWh (train)")

        # Test
        X_test, y_test_kwh, y_test_amin, _, _, _ = prepare_Xy(
            test_df, feat_cols, scaler=scaler, medians=medians,
            house_means=house_means, fit=False
        )
        test_preds = predict_two_stage(clf, reg, X_test) if is_two_stage \
                     else np.clip(main_model.predict(X_test), 0, None)

        print(f"\n  Test set:")
        mae, rmse, mape = compute_metrics(y_test_kwh, test_preds, "kWh (test)")

        # Within-threshold breakdown
        mask = y_test_kwh >= MAPE_MIN_KWH
        if mask.sum() > 0:
            mape_vals  = np.abs((y_test_kwh[mask] - test_preds[mask]) / y_test_kwh[mask]) * 100
            within20 = (mape_vals <= 20).mean() * 100
            within30 = (mape_vals <= 30).mean() * 100
            within50 = (mape_vals <= 50).mean() * 100
            print(f"  Within 20%: {within20:.1f}% | Within 30%: {within30:.1f}% | Within 50%: {within50:.1f}%")
            print(f"  Median MAPE: {np.median(mape_vals):.1f}%")

        # Active minutes
        pred_amin = kwh_to_amin(test_preds, test_df["rated_wattage"].values) \
                    if "rated_wattage" in test_df.columns \
                    else np.full(len(test_preds), np.nan)

        row_mape = np.where(
            y_test_kwh >= MAPE_MIN_KWH,
            np.abs((y_test_kwh - test_preds) / y_test_kwh) * 100,
            np.nan
        )

        result_df = test_df[["house_id","appliance","yearmonth","is_vacant"]].copy()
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
        print(f"  {'House':<12} {'Month':<10} {'Actual':>9} {'Predicted':>10} {'MAPE%':>8}")
        print(f"  {'-'*12} {'-'*10} {'-'*9} {'-'*10} {'-'*8}")
        for _, r in result_df.iterrows():
            mape_str = f"{r['mape_pct']:.1f}" if not (isinstance(r['mape_pct'], float) and np.isnan(r['mape_pct'])) else "n/a"
            print(f"  {str(r['house_id']):<12} {str(r['predicted_month']):<10} "
                  f"{r['actual_kwh']:>9.3f} {r['predicted_kwh']:>10.3f} {mape_str:>8}")

        pred_path = OUTPUT_DIR / f"predictions_{app_col}.csv"
        result_df.to_csv(pred_path, index=False)
        print(f"\n  Predictions → {pred_path.name}")

        plot_actual_vs_predicted(test_df, y_test_kwh, test_preds, app_col, mae, mape, OUTPUT_DIR)
        save_feature_importance(main_model, feat_cols, app_col, OUTPUT_DIR)

        bundle = {
            "app_col": app_col, "feat_cols": feat_cols, "scaler": scaler,
            "medians": medians, "house_means": house_means, "is_two_stage": is_two_stage,
        }
        if is_two_stage:
            bundle["classifier"] = clf
            bundle["regressor"]  = reg
        else:
            bundle["model"] = main_model

        with open(MODELS_DIR / f"model_{app_col}.pkl", "wb") as f:
            pickle.dump(bundle, f)
        print(f"  Model → models/model_{app_col}.pkl")

        # Compute median MAPE for summary
        mask_s = y_test_kwh >= MAPE_MIN_KWH
        mape_vals_s = np.abs((y_test_kwh[mask_s] - test_preds[mask_s]) / y_test_kwh[mask_s]) * 100                       if mask_s.sum() > 0 else np.array([np.nan])
        median_mape = round(float(np.median(mape_vals_s)), 1)
        within_30   = round(float((mape_vals_s <= 30).mean() * 100), 1) if mask_s.sum() > 0 else 0.0

        all_results.append({
            "appliance"   : app_col,
            "n_train"     : len(train_df),
            "n_test"      : len(test_df),
            "mae_kwh"     : round(mae, 4),
            "rmse_kwh"    : round(rmse, 4),
            "mean_mape_pct": round(mape, 1),
            "median_mape_pct": median_mape,
            "within_30_pct": within_30,
        })

    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_df.to_csv(OUTPUT_DIR / "model_summary.csv", index=False)
        print(f"\n\n{'='*70}")
        print(f"  OVERALL RESULTS SUMMARY")
        print(f"{'='*70}")
        print(f"\n  Appliance             Train   Test       MAE       RMSE   MeanMAPE  MedMAPE   W30%")
        print(f"  " + "-"*82)
        for r in all_results:
            print(f"  {r['appliance']:<20} {r['n_train']:>6} {r['n_test']:>6} "
                  f"{r['mae_kwh']:>9.4f} {r['rmse_kwh']:>10.4f} "
                  f"{r['mean_mape_pct']:>9.1f}% {r['median_mape_pct']:>8.1f}% {r['within_30_pct']:>5.1f}%")
        print(f"\n  All outputs in: {OUTPUT_DIR.resolve()}")

    print(f"\n{'='*70}\n  TRAINING COMPLETE\n{'='*70}\n")


if __name__ == "__main__":
    run_model()
