"""
=============================================================================
  WEEKLY LEAVE-ONE-DATASET-OUT (LODO) EVALUATION
  -----------------------------------------------------------------------
  For each of 4 datasets held out as zero-shot test:
    Train on remaining 3 datasets (all houses combined)
    Evaluate internally (house-based split within training data)
    Evaluate zero-shot on held-out dataset (all houses)

  Datasets : PLEGMA, DEDDIAG, UKDALE, REFIT
  Appliances: FRIDGE (MLP), WASHING_MACHINE (TwoStage-LGBM)
  Granularity: WEEKLY

  Reports per fold per appliance:
    Internal (house-split):
      W30%, MAE, MedMAPE, RMSE
      Classification: Accuracy, Precision, Recall, F1, Specificity
    Zero-shot (held-out dataset):
      W30%, MAE, MedMAPE, RMSE
      Classification: same
      Per-house W30% breakdown

  OUTPUT -> weekly_results/lodo/
    weekly_lodo_summary.csv
    weekly_lodo_perhouse_{APPLIANCE}_{TEST_DATASET}.csv
    weekly_lodo_confusion_{APPLIANCE}_{SPLIT}_{DATASET}.png
    weekly_lodo_results_table.png   (summary bar chart)
=============================================================================
"""
import warnings, math, itertools, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
import lightgbm as lgb
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =============================================================================
#  MLP
# =============================================================================
HIDDEN_DIMS = [128, 64, 32]; DROPOUT = 0.3

class ApplianceMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        prev = input_dim
        for h in HIDDEN_DIMS:
            layers += [nn.Linear(prev,h), nn.ReLU(), nn.Dropout(DROPOUT)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x).squeeze(-1)

# =============================================================================
#  CONFIG
# =============================================================================
BASE       = Path(r"W:\Projects\Grad Project")
WEEKLY_DIR = BASE / "weekly_preprocessed"
OUTPUT_DIR = BASE / "weekly_results" / "lodo"

DATASET_DIRS = {
    "PLEGMA":  WEEKLY_DIR / "plegma",
    "DEDDIAG": WEEKLY_DIR / "deddiag",
    "UKDALE":  WEEKLY_DIR / "ukdale",
    "REFIT":   WEEKLY_DIR / "refit",
}
FILE_PATTERNS = {
    "PLEGMA":  "combined_{}_plegma_weekly.csv",
    "DEDDIAG": "combined_{}_deddiag_weekly.csv",
    "UKDALE":  "combined_{}_ukdale_weekly.csv",
    "REFIT":   "combined_{}_refit_weekly.csv",
}

FRIDGE_OUTLIERS = {
    "REFIT_House_01","REFIT_House_04",
    "REFIT_House_16","REFIT_House_17","REFIT_House_19",
}

DATASETS   = ["PLEGMA","DEDDIAG","UKDALE","REFIT"]
APPLIANCES = ["FRIDGE","WASHING_MACHINE"]

SEED             = 42
HOUSE_TEST_RATIO = 0.20
MAPE_MIN         = 0.1
ON_THRESH        = 0.125   # weekly kWh threshold for on/off

EPOCHS = 150; BATCH = 32; LR = 1e-3
TWO_STAGE_THRESH = {"WASHING_MACHINE": 0.2}

LGBM_PARAMS = dict(
    n_estimators=300, learning_rate=0.05, num_leaves=31,
    min_child_samples=5, subsample=0.8, colsample_bytree=0.8,
    random_state=SEED, verbose=-1)

# =============================================================================
#  DATA LOADING
# =============================================================================
def load_dataset(dataset, appliance):
    path = DATASET_DIRS[dataset] / FILE_PATTERNS[dataset].format(appliance)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["_target"] = pd.to_numeric(df["kwh_total"], errors="coerce")
    df = df[df["_target"] >= 0].dropna(subset=["_target"])
    df["dataset"] = dataset
    # Ensure house_id prefixed with dataset name
    if not df["house_id"].str.upper().str.startswith(dataset.upper()).any():
        df["house_id"] = dataset + "_" + df["house_id"].astype(str)
    # REFIT FRIDGE outlier exclusion
    if dataset == "REFIT" and appliance == "FRIDGE":
        before = df["house_id"].nunique()
        df = df[~df["house_id"].isin(FRIDGE_OUTLIERS)]
        dropped = before - df["house_id"].nunique()
        if dropped > 0:
            print(f"    [REFIT FRIDGE] {dropped} outlier houses excluded")
    return df

def get_feature_cols(df):
    exclude = {"house_id","dataset","appliance","iso_year","iso_week",
               "week_start","week_end","_target","kwh","kwh_total",
               "is_synthetic"}
    exclude.update([c for c in df.columns
                    if c.startswith("kwh_") and "lag" not in c
                    and "roll" not in c and "same" not in c
                    and "mean_cons" not in c])
    return [c for c in df.columns if c not in exclude
            and df[c].dtype in [np.float64,np.float32,np.int64,np.int32]]

def add_house_mean(df):
    """Compute house_mean_cons from this df's own data."""
    df = df.copy()
    if "house_mean_cons" in df.columns:
        df = df.drop(columns=["house_mean_cons"])
    hm = df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    return df.join(hm, on="house_id")

# =============================================================================
#  HOUSE-BASED SPLIT
# =============================================================================
def house_split(df, ratio=HOUSE_TEST_RATIO, seed=SEED):
    rng = np.random.RandomState(seed)
    train_parts, test_parts = [], []
    for ds, grp in df.groupby("dataset"):
        houses = grp["house_id"].unique()
        n_test = max(1, math.ceil(len(houses)*ratio))
        n_test = min(n_test, len(houses)-1) if len(houses)>1 else 0
        if n_test == 0:
            train_parts.append(grp); continue
        test_h  = rng.choice(houses, size=n_test, replace=False)
        train_h = [h for h in houses if h not in test_h]
        train_parts.append(grp[grp["house_id"].isin(train_h)])
        test_parts.append(grp[grp["house_id"].isin(test_h)])
    tr = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    te = pd.concat(test_parts,  ignore_index=True) if test_parts  else pd.DataFrame()
    return tr, te

# =============================================================================
#  TRAIN FUNCTIONS
# =============================================================================
def train_mlp(X, y, input_dim):
    torch.manual_seed(SEED)
    model  = ApplianceMLP(input_dim)
    opt    = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    crit   = nn.HuberLoss(delta=1.0)
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32),
                      torch.tensor(y, dtype=torch.float32)),
        batch_size=BATCH, shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
    model.eval()
    return model

def pred_mlp(model, X):
    with torch.no_grad():
        return np.clip(
            model(torch.tensor(X, dtype=torch.float32)).numpy(), 0, None)

def train_two_stage(X, y, appliance):
    thresh = TWO_STAGE_THRESH.get(appliance, 0.2)
    y_bin  = (y > thresh).astype(int)
    n_cls  = len(np.unique(y_bin))
    reg    = lgb.LGBMRegressor(**LGBM_PARAMS)
    if n_cls < 2:
        clf = None; reg.fit(X, y)
    else:
        clf = LogisticRegression(max_iter=500, random_state=SEED)
        clf.fit(X, y_bin)
        mask = y > thresh
        reg.fit(X[mask], y[mask]) if mask.sum() >= 5 else reg.fit(X, y)
    return clf, reg

def pred_two_stage(clf, reg, X):
    rp = np.clip(reg.predict(X), 0, None)
    if clf is None: return rp
    prob = clf.predict_proba(X)[:, 1]
    return np.where(prob >= 0.5, rp, 0.0)

# =============================================================================
#  METRICS
# =============================================================================
def kwh_metrics(y_true, y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32), 0, None)
    if len(y) == 0:
        return dict(w30=None, mae=None, med_mape=None, rmse=None, n=0)
    mae  = float(mean_absolute_error(y, yp))
    rmse = float(np.sqrt(mean_squared_error(y, yp)))
    mask = y >= MAPE_MIN
    mmp  = float(np.median(np.abs(y[mask]-yp[mask])/y[mask])*100) \
           if mask.sum() > 0 else None
    w30  = float(np.mean(np.abs(y-yp)/np.maximum(y, 0.05) <= 0.30)*100)
    return dict(w30=round(w30,1), mae=round(mae,4),
                med_mape=round(mmp,1) if mmp else None,
                rmse=round(rmse,4), n=int(len(y)))

def clf_metrics(y_true, y_pred, thresh=ON_THRESH):
    yt = (np.array(y_true)  > thresh).astype(int)
    yp = (np.clip(np.array(y_pred), 0, None) > thresh).astype(int)
    if len(np.unique(yt)) < 2:
        return dict(accuracy=None, precision=None, recall=None,
                    f1=None, specificity=None,
                    tp=None, fp=None, fn=None, tn=None,
                    n_on=int(yt.sum()), n_off=int((1-yt).sum()))
    cm      = confusion_matrix(yt, yp)
    tn,fp,fn,tp = cm.ravel() if cm.size==4 else (0,0,0,0)
    spec    = float(tn/(tn+fp)) if (tn+fp)>0 else 0.0
    return dict(
        accuracy   =round(float(accuracy_score(yt,yp))*100, 1),
        precision  =round(float(precision_score(yt,yp,zero_division=0))*100, 1),
        recall     =round(float(recall_score(yt,yp,zero_division=0))*100, 1),
        f1         =round(float(f1_score(yt,yp,zero_division=0))*100, 1),
        specificity=round(spec*100, 1),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
        n_on=int(yt.sum()), n_off=int((1-yt).sum()))

# =============================================================================
#  PLOT HELPERS
# =============================================================================
def plot_confusion(y_true, y_pred, title, out_path, thresh=ON_THRESH):
    yt = (np.array(y_true)  > thresh).astype(int)
    yp = (np.clip(np.array(y_pred),0,None) > thresh).astype(int)
    if len(np.unique(yt)) < 2:
        return
    cm   = confusion_matrix(yt, yp)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ConfusionMatrixDisplay(cm, display_labels=["OFF","ON"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=130); plt.close(fig)

def plot_perhouse_w30(house_df, title, out_path):
    s = house_df.sort_values("w30", ascending=True)
    colors = ["#2ecc71" if v>=70 else "#e67e22" if v>=50
              else "#e74c3c" for v in s["w30"]]
    fig, ax = plt.subplots(figsize=(9, max(3, len(s)*0.42)))
    bars = ax.barh(s["house_id"], s["w30"],
                   color=colors, edgecolor="white", height=0.6)
    ax.set_xlabel("W30% (zero-shot)", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(0, 110)
    ax.axvline(70, color="green",  ls="--", lw=1, label="70%")
    ax.axvline(50, color="orange", ls="--", lw=1, label="50%")
    ax.legend(fontsize=9)
    for bar, v in zip(bars, s["w30"]):
        ax.text(v+0.5, bar.get_y()+bar.get_height()/2,
                f"{v:.1f}%", va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=130); plt.close(fig)

def plot_summary_bar(summary_df, out_path):
    """Grouped bar chart: Internal W30 vs Test W30 per fold."""
    appliances = summary_df["appliance"].unique()
    fig, axes  = plt.subplots(1, len(appliances),
                              figsize=(7*len(appliances), 6), squeeze=False)
    fig.suptitle("LODO — Internal vs Zero-Shot W30% by Held-Out Dataset",
                 fontsize=13, fontweight="bold")

    for ax, ap in zip(axes[0], appliances):
        sub   = summary_df[summary_df["appliance"]==ap].copy()
        sub   = sub.sort_values("test_w30", ascending=False)
        x     = np.arange(len(sub)); width = 0.35
        b1    = ax.bar(x-width/2, sub["internal_test_w30"], width,
                       color="#3498db", label="Internal house-split", edgecolor="white")
        b2    = ax.bar(x+width/2, sub["test_w30"], width,
                       color="#e74c3c", label="Zero-shot (held-out)", edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["test_dataset"], fontsize=10)
        ax.set_ylabel("W30%", fontsize=11)
        ax.set_title(ap.replace("_"," "), fontsize=11, fontweight="bold")
        ax.set_ylim(0, 110)
        ax.axhline(70, color="green",  ls="--", lw=0.8, label="70%")
        ax.axhline(50, color="orange", ls="--", lw=0.8, label="50%")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(list(b1)+list(b2),
                          list(sub["internal_test_w30"])+list(sub["test_w30"])):
            if v:
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                        f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  [PLOT] {out_path.name}")

def plot_f1_summary(summary_df, out_path):
    """F1 comparison: internal vs zero-shot."""
    appliances = summary_df["appliance"].unique()
    fig, axes  = plt.subplots(1, len(appliances),
                              figsize=(7*len(appliances), 6), squeeze=False)
    fig.suptitle("LODO — On/Off Classification F1 by Held-Out Dataset",
                 fontsize=13, fontweight="bold")
    for ax, ap in zip(axes[0], appliances):
        sub = summary_df[summary_df["appliance"]==ap].sort_values("test_f1",ascending=False)
        x   = np.arange(len(sub)); width = 0.35
        ax.bar(x-width/2, sub["internal_test_f1"].fillna(0), width,
               color="#3498db", label="Internal", edgecolor="white")
        ax.bar(x+width/2, sub["test_f1"].fillna(0), width,
               color="#e74c3c", label="Zero-shot", edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["test_dataset"], fontsize=10)
        ax.set_ylabel("F1 (%)", fontsize=11)
        ax.set_title(ap.replace("_"," "), fontsize=11, fontweight="bold")
        ax.set_ylim(0, 110)
        ax.axhline(70, color="green",  ls="--", lw=0.8)
        ax.axhline(90, color="navy",   ls="--", lw=0.8)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  [PLOT] {out_path.name}")

# =============================================================================
#  RUN ONE LODO FOLD
# =============================================================================
def run_fold(appliance, test_dataset, train_datasets):
    """
    Train on train_datasets, evaluate internally (house-split) and
    zero-shot on test_dataset.
    Returns: (summary_dict, perhouse_df) or (None, None) on failure.
    """
    print(f"\n  Train: {'+'.join(train_datasets)}  →  Test: {test_dataset}")

    # ── Load training data ────────────────────────────────────────────────────
    train_parts = []
    for ds in train_datasets:
        df = load_dataset(ds, appliance)
        if df is not None and len(df) > 0:
            train_parts.append(df)
            print(f"    {ds}: {df['house_id'].nunique()} houses, {len(df)} weeks")
    if not train_parts:
        print("    [SKIP] no training data"); return None, None
    train_all = pd.concat(train_parts, ignore_index=True)
    train_all = add_house_mean(train_all)

    # ── Internal house-based split ────────────────────────────────────────────
    int_train, int_test = house_split(train_all)
    if len(int_train) < 20 or len(int_test) < 5:
        print("    [SKIP] insufficient internal split data"); return None, None

    feat_cols = get_feature_cols(int_train)
    if not feat_cols:
        print("    [SKIP] no feature columns"); return None, None

    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(
        int_train[feat_cols].fillna(0).values.astype(np.float32))
    X_ite  = scaler.transform(
        int_test[feat_cols].fillna(0).values.astype(np.float32))
    y_tr   = int_train["_target"].values.astype(np.float32)
    y_ite  = int_test["_target"].values.astype(np.float32)

    # ── Train model ───────────────────────────────────────────────────────────
    try:
        if appliance == "FRIDGE":
            model       = train_mlp(X_tr, y_tr, X_tr.shape[1])
            p_tr        = pred_mlp(model, X_tr)
            p_ite       = pred_mlp(model, X_ite)
            algo        = "MLP"
        else:
            clf, reg    = train_two_stage(X_tr, y_tr, appliance)
            p_tr        = pred_two_stage(clf, reg, X_tr)
            p_ite       = pred_two_stage(clf, reg, X_ite)
            algo        = "TwoStage-LGBM"
    except Exception as e:
        print(f"    [ERROR] training: {e}"); return None, None

    # ── Internal metrics ──────────────────────────────────────────────────────
    int_train_kwh = kwh_metrics(y_tr,  p_tr)
    int_test_kwh  = kwh_metrics(y_ite, p_ite)
    int_test_clf  = clf_metrics(y_ite,  p_ite)

    print(f"    Internal train W30%={int_train_kwh['w30']}%  "
          f"test W30%={int_test_kwh['w30']}%  "
          f"F1={int_test_clf['f1']}%")

    # Confusion matrix — internal
    plot_confusion(
        y_ite, p_ite,
        f"{appliance.replace('_',' ')} Internal\n"
        f"Train:{'+'.join(train_datasets)}",
        OUTPUT_DIR /
        f"lodo_confusion_{appliance}_internal_test_{test_dataset}.png")

    # ── Retrain on ALL training data for zero-shot eval ───────────────────────
    train_all_full = add_house_mean(
        pd.concat(train_parts, ignore_index=True))
    feat_cols_full = get_feature_cols(train_all_full)
    scaler_full    = StandardScaler()
    X_full = scaler_full.fit_transform(
        train_all_full[feat_cols_full].fillna(0).values.astype(np.float32))
    y_full = train_all_full["_target"].values.astype(np.float32)

    try:
        if appliance == "FRIDGE":
            model_full = train_mlp(X_full, y_full, X_full.shape[1])
        else:
            clf_full, reg_full = train_two_stage(X_full, y_full, appliance)
    except Exception as e:
        print(f"    [ERROR] full retrain: {e}"); return None, None

    # ── Load test dataset ─────────────────────────────────────────────────────
    test_df = load_dataset(test_dataset, appliance)
    if test_df is None or len(test_df) == 0:
        print(f"    [SKIP] no test data for {test_dataset}"); return None, None
    test_df = add_house_mean(test_df)

    print(f"    Test dataset {test_dataset}: "
          f"{test_df['house_id'].nunique()} houses, {len(test_df)} weeks")

    # Align features
    for c in feat_cols_full:
        if c not in test_df.columns: test_df[c] = 0.0
    X_test = scaler_full.transform(
        test_df[feat_cols_full].fillna(0).values.astype(np.float32))
    y_test = test_df["_target"].values.astype(np.float32)

    if appliance == "FRIDGE":
        p_test = pred_mlp(model_full, X_test)
    else:
        p_test = pred_two_stage(clf_full, reg_full, X_test)

    # ── Zero-shot metrics ─────────────────────────────────────────────────────
    test_kwh = kwh_metrics(y_test, p_test)
    test_clf = clf_metrics(y_test, p_test)

    print(f"    Zero-shot W30%={test_kwh['w30']}%  "
          f"F1={test_clf['f1']}%")

    # Confusion matrix — zero-shot
    plot_confusion(
        y_test, p_test,
        f"{appliance.replace('_',' ')} Zero-Shot\n"
        f"Test:{test_dataset}",
        OUTPUT_DIR /
        f"lodo_confusion_{appliance}_zeroshot_{test_dataset}.png")

    # ── Per-house zero-shot breakdown ─────────────────────────────────────────
    test_df_copy       = test_df.copy()
    test_df_copy["_pred"] = p_test
    perhouse_rows = []
    for house, grp in test_df_copy.groupby("house_id"):
        mk = kwh_metrics(grp["_target"].values, grp["_pred"].values)
        mc = clf_metrics(grp["_target"].values, grp["_pred"].values)
        perhouse_rows.append({
            "house_id":    house,
            "n_weeks":     len(grp),
            "mean_actual": round(grp["_target"].mean(), 3),
            "mean_pred":   round(grp["_pred"].mean(),   3),
            "w30":         mk["w30"],
            "mae":         mk["mae"],
            "med_mape":    mk["med_mape"],
            "f1":          mc["f1"],
            "recall":      mc["recall"],
            "precision":   mc["precision"],
            "specificity": mc["specificity"],
        })
    perhouse_df = pd.DataFrame(perhouse_rows).sort_values("house_id")
    perhouse_df["appliance"]    = appliance
    perhouse_df["test_dataset"] = test_dataset
    perhouse_df["train_datasets"] = "+".join(train_datasets)

    # Per-house W30% plot
    plot_perhouse_w30(
        perhouse_df,
        f"{appliance.replace('_',' ')} — Zero-Shot on {test_dataset}\n"
        f"Trained on {'+'.join(train_datasets)}",
        OUTPUT_DIR / f"lodo_perhouse_{appliance}_{test_dataset}.png")

    # ── Summary dict ──────────────────────────────────────────────────────────
    # ── Save LODO model artifact ──────────────────────────────────────────────
    lodo_models_dir = OUTPUT_DIR / "models"
    lodo_models_dir.mkdir(parents=True, exist_ok=True)
    lodo_artifact = {
        "appliance":    appliance,
        "test_dataset": test_dataset,
        "train_datasets": train_datasets,
        "algo":         algo,
        "feat_cols":    feat_cols_full,
        "scaler":       scaler_full,
        "datasets":     train_datasets,
    }
    # Save model weights
    try:
        if appliance == "FRIDGE":
            lodo_artifact["model"] = model_full
        else:
            lodo_artifact["clf"] = clf_full
            lodo_artifact["reg"] = reg_full
        import pickle
        pkl_path = lodo_models_dir / f"{appliance}_lodo_{test_dataset}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(lodo_artifact, f)
        print(f"    [SAVED] {pkl_path.name}")
    except Exception as e:
        print(f"    [WARN] Could not save LODO model: {e}")

    summary = {
        "appliance":           appliance,
        "test_dataset":        test_dataset,
        "train_datasets":      "+".join(train_datasets),
        "algorithm":           algo,
        # Internal
        "internal_train_w30":  int_train_kwh["w30"],
        "internal_test_w30":   int_test_kwh["w30"],
        "internal_test_mae":   int_test_kwh["mae"],
        "internal_test_f1":    int_test_clf["f1"],
        "internal_test_recall":int_test_clf["recall"],
        "internal_test_prec":  int_test_clf["precision"],
        "internal_test_spec":  int_test_clf["specificity"],
        "internal_n_on":       int_test_clf["n_on"],
        "internal_n_off":      int_test_clf["n_off"],
        # Zero-shot
        "test_houses":         test_df["house_id"].nunique(),
        "test_weeks":          len(test_df),
        "test_w30":            test_kwh["w30"],
        "test_mae":            test_kwh["mae"],
        "test_med_mape":       test_kwh["med_mape"],
        "test_rmse":           test_kwh["rmse"],
        "test_f1":             test_clf["f1"],
        "test_recall":         test_clf["recall"],
        "test_precision":      test_clf["precision"],
        "test_specificity":    test_clf["specificity"],
        "test_accuracy":       test_clf["accuracy"],
        "test_n_on":           test_clf["n_on"],
        "test_n_off":          test_clf["n_off"],
        "test_tp":             test_clf["tp"],
        "test_fp":             test_clf["fp"],
        "test_fn":             test_clf["fn"],
        "test_tn":             test_clf["tn"],
    }
    return summary, perhouse_df

# =============================================================================
#  MAIN
# =============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  WEEKLY LEAVE-ONE-DATASET-OUT EVALUATION")
    print(f"  Datasets : {DATASETS}")
    print(f"  Appliances: {APPLIANCES}")
    print(f"  For each fold: train on 3 datasets, test zero-shot on 4th")
    print(f"{'='*70}\n")

    all_summary  = []
    all_perhouse = []

    for appliance in APPLIANCES:
        print(f"\n{'='*70}")
        print(f"  APPLIANCE: {appliance}")
        print(f"{'='*70}")

        for test_ds in DATASETS:
            train_ds = [d for d in DATASETS if d != test_ds]
            summary, perhouse = run_fold(appliance, test_ds, train_ds)
            if summary is None: continue
            all_summary.append(summary)
            if perhouse is not None:
                all_perhouse.append(perhouse)

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    if all_summary:
        df_sum = pd.DataFrame(all_summary)
        df_sum.to_csv(OUTPUT_DIR/"weekly_lodo_summary.csv", index=False)
        print(f"\n[SAVED] weekly_lodo_summary.csv")

    if all_perhouse:
        pd.concat(all_perhouse, ignore_index=True).to_csv(
            OUTPUT_DIR/"weekly_lodo_perhouse.csv", index=False)
        print(f"[SAVED] weekly_lodo_perhouse.csv")

    # ── Print master results table ────────────────────────────────────────────
    if all_summary:
        df_sum = pd.DataFrame(all_summary)
        plot_summary_bar(df_sum, OUTPUT_DIR/"weekly_lodo_w30_summary.png")
        plot_f1_summary( df_sum, OUTPUT_DIR/"weekly_lodo_f1_summary.png")

        print(f"\n\n{'='*70}")
        print(f"  LODO RESULTS — KWH PREDICTION (W30%)")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<22} {'Test DS':<10} {'Train DS':<28} "
              f"{'IntW30':>7} {'TestW30':>8} {'MedMAPE':>8} {'RMSE':>8}")
        print(f"  {'-'*97}")
        for ap in APPLIANCES:
            rows = sorted([r for r in all_summary if r["appliance"]==ap],
                          key=lambda r: r["test_w30"] or 0, reverse=True)
            for r in rows:
                print(f"  {r['appliance']:<22} {r['test_dataset']:<10} "
                      f"{r['train_datasets']:<28} "
                      f"{str(r['internal_test_w30'])+'%':>7} "
                      f"{str(r['test_w30'])+'%':>8} "
                      f"{str(r['test_med_mape'])+'%':>8} "
                      f"{str(r['test_rmse']):>8}")
            print()

        print(f"\n{'='*70}")
        print(f"  LODO RESULTS — ON/OFF CLASSIFICATION (F1)")
        print(f"{'='*70}")
        print(f"\n  {'Appliance':<22} {'Test DS':<10} "
              f"{'IntF1':>6} {'TestF1':>7} {'Prec':>7} "
              f"{'Rec':>6} {'Spec':>7} {'Acc':>7}")
        print(f"  {'-'*79}")
        for ap in APPLIANCES:
            rows = sorted([r for r in all_summary if r["appliance"]==ap],
                          key=lambda r: r["test_f1"] or 0, reverse=True)
            for r in rows:
                print(f"  {r['appliance']:<22} {r['test_dataset']:<10} "
                      f"{str(r['internal_test_f1'])+'%':>6} "
                      f"{str(r['test_f1'])+'%':>7} "
                      f"{str(r['test_precision'])+'%':>7} "
                      f"{str(r['test_recall'])+'%':>6} "
                      f"{str(r['test_specificity'])+'%':>7} "
                      f"{str(r['test_accuracy'])+'%':>7}")
            print()

        # Best result per appliance
        print(f"{'='*70}")
        print(f"  BEST ZERO-SHOT RESULT PER APPLIANCE")
        print(f"{'='*70}")
        for ap in APPLIANCES:
            rows = [r for r in all_summary if r["appliance"]==ap
                    and r["test_w30"] is not None]
            if not rows: continue
            best = max(rows, key=lambda r: r["test_w30"])
            print(f"\n  {ap}:")
            print(f"    Best test dataset : {best['test_dataset']}")
            print(f"    Trained on        : {best['train_datasets']}")
            print(f"    Test W30%         : {best['test_w30']}%")
            print(f"    Test F1           : {best['test_f1']}%")
            print(f"    Test MedMAPE      : {best['test_med_mape']}%")

    print(f"\n{'='*70}")
    print(f"  COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    run()
