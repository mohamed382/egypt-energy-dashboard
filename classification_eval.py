"""
=============================================================================
  APPLIANCE ON/OFF CLASSIFICATION EVALUATION
  -------------------------------------------
  Evaluates how well each trained model detects whether an appliance
  was used or not in a given period (month or week).

  This is separate from kWh prediction accuracy (W30%) — it answers:
    "Did the model correctly identify WHEN the appliance was active?"

  Metrics reported:
    Accuracy   — overall correct on/off predictions
    Precision  — of predicted ON months, how many were truly ON
    Recall     — of truly ON months, how many were predicted ON
    F1         — harmonic mean of precision and recall
    Specificity— of truly OFF months, how many were predicted OFF
    Confusion matrix (TP, FP, FN, TN)

  Evaluated on:
    1. Monthly internal test sets (Variant F house-split models)
       FRIDGE, WASHING_MACHINE, WATER_HEATER, AC
       Datasets: PLEGMA, DEDDIAG, UKDALE

    2. REFIT monthly zero-shot
       FRIDGE (outliers excluded), WASHING_MACHINE

    3. Weekly internal test sets (weekly_model_houses.py models)
       FRIDGE, WASHING_MACHINE (where weekly data available)

    4. REFIT weekly zero-shot
       FRIDGE, WASHING_MACHINE

  ON/OFF threshold per appliance (monthly kWh):
    FRIDGE:          > 0.5 kWh  = ON
    WASHING_MACHINE: > 0.5 kWh  = ON
    WATER_HEATER:    > 0.5 kWh  = ON
    AC:              > 0.5 kWh  = ON
    (weekly: threshold / 4 since weekly values ~4x smaller)

  OUTPUT -> classification_results/
    classification_monthly_internal.csv
    classification_monthly_refit.csv
    classification_weekly_internal.csv
    classification_weekly_refit.csv
    classification_summary.csv          (all results in one table)
    confusion_matrix_{appliance}_{split}.png
=============================================================================
"""

import warnings, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
import torch, torch.nn as nn

warnings.filterwarnings("ignore")

# =============================================================================
#  MLP CLASS
# =============================================================================
HIDDEN_DIMS = [128, 64, 32]
DROPOUT     = 0.3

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
BASE        = Path(r"W:\Projects\Grad Project")
OUTPUT_DIR  = BASE / "classification_results"

# Monthly model paths (Variant F)
MONTHLY_MODELS_DIR = BASE / "model_results_F" / "models"

# Weekly model paths
WEEKLY_MODELS_DIR  = BASE / "weekly_results" / "houses" / "models"

# Monthly data paths (combined training CSVs)
DATASET_PATHS = {
    "PLEGMA":  BASE / "preprocessed_data",
    "DEDDIAG": BASE / "deddiag_preprocessed",
    "UKDALE":  BASE / "ukdale_preprocessed",
}
DATASET_FILE_PATTERNS = {
    "PLEGMA":  "combined_{}.csv",
    "DEDDIAG": "combined_{}_deddiag.csv",
    "UKDALE":  "combined_{}_ukdale.csv",
}

# REFIT monthly
REFIT_MONTHLY_DIR = BASE / "refit_preprocessed"
REFIT_MONTHLY_CSV = {
    "FRIDGE":          REFIT_MONTHLY_DIR / "combined_FRIDGE_refit.csv",
    "WASHING_MACHINE": REFIT_MONTHLY_DIR / "combined_WASHING_MACHINE_refit.csv",
}

# Weekly data paths
WEEKLY_DIR = BASE / "weekly_preprocessed"
WEEKLY_DATASET_PATHS = {
    "PLEGMA":  WEEKLY_DIR / "plegma",
    "DEDDIAG": WEEKLY_DIR / "deddiag",
    "UKDALE":  WEEKLY_DIR / "ukdale",
}
WEEKLY_FILE_PATTERNS = {
    "PLEGMA":  "combined_{}_plegma_weekly.csv",
    "DEDDIAG": "combined_{}_deddiag_weekly.csv",
    "UKDALE":  "combined_{}_ukdale_weekly.csv",
}
REFIT_WEEKLY_DIR = WEEKLY_DIR / "refit"
REFIT_WEEKLY_CSV = {
    "FRIDGE":          REFIT_WEEKLY_DIR / "combined_FRIDGE_refit_weekly.csv",
    "WASHING_MACHINE": REFIT_WEEKLY_DIR / "combined_WASHING_MACHINE_refit_weekly.csv",
}

FRIDGE_OUTLIERS = {
    "REFIT_House_01","REFIT_House_04",
    "REFIT_House_16","REFIT_House_17","REFIT_House_19",
}

# On/off thresholds
MONTHLY_ON_THRESH = {
    "FRIDGE":0.5,"WASHING_MACHINE":0.5,"WATER_HEATER":0.5,"AC":0.5
}
WEEKLY_ON_THRESH = {k:v/4.0 for k,v in MONTHLY_ON_THRESH.items()}

APPLIANCES = ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]
HOUSE_TEST_RATIO = 0.20

# =============================================================================
#  LOAD MONTHLY MODEL
# =============================================================================
def load_monthly_model(appliance):
    path = MONTHLY_MODELS_DIR / f"{appliance}_best_F.pkl"
    if not path.exists():
        return None
    with open(path,"rb") as f:
        return pickle.load(f)

def load_weekly_model(appliance):
    path = WEEKLY_MODELS_DIR / f"{appliance}_weekly_house_split.pkl"
    if not path.exists():
        return None
    with open(path,"rb") as f:
        return pickle.load(f)

# =============================================================================
#  PREDICT RAW KWH
# =============================================================================
def predict_kwh(artifact, df, feat_cols_override=None):
    feat_cols = feat_cols_override or artifact["feat_cols"]
    scaler    = artifact["scaler"]
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0
    # Add house_mean_cons if needed
    if "house_mean_cons" in feat_cols and "house_mean_cons" not in df.columns:
        if "_target" in df.columns:
            hm = df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
            df = df.join(hm, on="house_id")
        else:
            df["house_mean_cons"] = 0.0
    X  = df[feat_cols].fillna(0).values.astype(np.float32)
    Xs = scaler.transform(X)

    kind = artifact.get("type", artifact.get("algo","lgbm"))

    if kind in ("mlp","MLP"):
        m = artifact["model"]; m.eval()
        with torch.no_grad():
            return np.clip(m(torch.tensor(Xs,dtype=torch.float32)).numpy(),0,None)
    elif kind in ("two_stage","TwoStage-LGBM"):
        clf = artifact.get("clf")
        rp  = np.clip(artifact["reg"].predict(Xs),0,None)
        if clf is None: return rp
        prob = clf.predict_proba(Xs)[:,1]
        return np.where(prob>=0.5,rp,0.0)
    elif "model" in artifact:
        return np.clip(artifact["model"].predict(Xs),0,None)
    elif "reg" in artifact:
        return np.clip(artifact["reg"].predict(Xs),0,None)
    return None

# =============================================================================
#  CLASSIFICATION METRICS
# =============================================================================
def classification_metrics(y_true_kwh, y_pred_kwh, threshold):
    y_true_bin = (y_true_kwh > threshold).astype(int)
    y_pred_bin = (y_pred_kwh > threshold).astype(int)

    if len(np.unique(y_true_bin)) < 2:
        return None   # only one class — metrics undefined

    acc  = float(accuracy_score(y_true_bin, y_pred_bin))
    prec = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
    rec  = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
    f1   = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    cm   = confusion_matrix(y_true_bin, y_pred_bin)
    tn,fp,fn,tp = cm.ravel() if cm.size==4 else (0,0,0,0)
    spec = float(tn/(tn+fp)) if (tn+fp)>0 else 0.0
    n_on  = int(y_true_bin.sum())
    n_off = int((1-y_true_bin).sum())

    return {
        "n_total":    len(y_true_bin),
        "n_on":       n_on,
        "n_off":      n_off,
        "pct_on":     round(n_on/len(y_true_bin)*100,1),
        "accuracy":   round(acc*100,1),
        "precision":  round(prec*100,1),
        "recall":     round(rec*100,1),
        "f1":         round(f1*100,1),
        "specificity":round(spec*100,1),
        "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
        "y_true_bin": y_true_bin,
        "y_pred_bin": y_pred_bin,
    }

# =============================================================================
#  HOUSE-BASED SPLIT (same as Variant F)
# =============================================================================
def house_split(df, ratio=HOUSE_TEST_RATIO, seed=42):
    import math
    rng = np.random.RandomState(seed)
    train_parts=[]; test_parts=[]
    for ds, grp in df.groupby("dataset"):
        houses = grp["house_id"].unique()
        n_test = max(1, math.ceil(len(houses)*ratio))
        n_test = min(n_test, len(houses)-1) if len(houses)>1 else 0
        if n_test==0:
            train_parts.append(grp); continue
        test_h  = rng.choice(houses, size=n_test, replace=False)
        train_h = [h for h in houses if h not in test_h]
        train_parts.append(grp[grp["house_id"].isin(train_h)])
        test_parts.append(grp[grp["house_id"].isin(test_h)])
    return (pd.concat(train_parts,ignore_index=True) if train_parts else pd.DataFrame(),
            pd.concat(test_parts, ignore_index=True) if test_parts  else pd.DataFrame())

# =============================================================================
#  PLOT CONFUSION MATRIX
# =============================================================================
def plot_cm(cm_vals, appliance, split_label, out_dir):
    tp,fp,fn,tn = cm_vals
    cm = np.array([[tn,fp],[fn,tp]])
    fig,ax = plt.subplots(figsize=(5,4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=["OFF","ON"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{appliance} — {split_label}\nOn/Off Classification",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    fname = f"confusion_{appliance}_{split_label.replace(' ','_')}.png"
    fig.savefig(out_dir/fname, dpi=130)
    plt.close(fig)

# =============================================================================
#  EVAL 1 — MONTHLY INTERNAL (house-split test houses)
# =============================================================================
def eval_monthly_internal():
    print(f"\n{'='*60}")
    print(f"  EVAL 1: MONTHLY INTERNAL (house-split test houses)")
    print(f"{'='*60}")
    rows = []
    for appliance in APPLIANCES:
        artifact = load_monthly_model(appliance)
        if artifact is None:
            print(f"  [SKIP] {appliance}: no model"); continue
        feat_cols = artifact["feat_cols"]
        # Load all datasets combined
        parts = []
        for ds, ds_dir in DATASET_PATHS.items():
            pattern = DATASET_FILE_PATTERNS[ds].format(appliance)
            path    = ds_dir / pattern
            if not path.exists(): continue
            df = pd.read_csv(path)
            df["dataset"] = ds
            kwh_col = "kwh_total" if "kwh_total" in df.columns else \
                      next((c for c in df.columns if "kwh" in c.lower()
                            and "lag" not in c and "roll" not in c), None)
            if kwh_col is None: continue
            df["_target"] = pd.to_numeric(df[kwh_col],errors="coerce")
            df = df[df["_target"]>=0].dropna(subset=["_target"])
            parts.append(df)
        if not parts: continue
        df_all = pd.concat(parts,ignore_index=True)
        _, test_df = house_split(df_all)
        if len(test_df)==0: continue

        preds = predict_kwh(artifact, test_df.copy())
        if preds is None: continue
        y     = test_df["_target"].values.astype(np.float32)
        thresh= MONTHLY_ON_THRESH[appliance]
        m     = classification_metrics(y, preds, thresh)
        if m is None: continue

        print(f"\n  {appliance} (monthly, house-split test):")
        print(f"    N={m['n_total']}  ON={m['n_on']} ({m['pct_on']}%)  "
              f"OFF={m['n_off']}")
        print(f"    Accuracy={m['accuracy']}%  Precision={m['precision']}%  "
              f"Recall={m['recall']}%  F1={m['f1']}%  Specificity={m['specificity']}%")
        print(f"    TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")

        rows.append({"granularity":"monthly","split":"house-split internal",
                     "appliance":appliance,**{k:v for k,v in m.items()
                     if k not in ("y_true_bin","y_pred_bin")}})
        plot_cm((m["tp"],m["fp"],m["fn"],m["tn"]),
                appliance,"monthly_internal",OUTPUT_DIR)
    return pd.DataFrame(rows)

# =============================================================================
#  EVAL 2 — MONTHLY REFIT ZERO-SHOT
# =============================================================================
def eval_monthly_refit():
    print(f"\n{'='*60}")
    print(f"  EVAL 2: MONTHLY REFIT ZERO-SHOT")
    print(f"{'='*60}")
    rows = []
    for appliance in ["FRIDGE","WASHING_MACHINE"]:
        artifact = load_monthly_model(appliance)
        if artifact is None: continue
        path = REFIT_MONTHLY_CSV.get(appliance)
        if path is None or not path.exists(): continue
        df = pd.read_csv(path)
        if "yearmonth" in df.columns:
            df = df.rename(columns={"yearmonth":"year_month"})
        df["_target"] = pd.to_numeric(df["kwh_total"],errors="coerce")
        df = df[df["_target"]>=0].dropna(subset=["_target"])
        if appliance=="FRIDGE":
            df = df[~df["house_id"].isin(FRIDGE_OUTLIERS)]

        preds = predict_kwh(artifact, df.copy())
        if preds is None: continue
        y     = df["_target"].values.astype(np.float32)
        thresh= MONTHLY_ON_THRESH[appliance]
        m     = classification_metrics(y, preds, thresh)
        if m is None: continue

        print(f"\n  {appliance} (monthly REFIT, outliers excl. for FRIDGE):")
        print(f"    N={m['n_total']}  ON={m['n_on']} ({m['pct_on']}%)  "
              f"OFF={m['n_off']}")
        print(f"    Accuracy={m['accuracy']}%  Precision={m['precision']}%  "
              f"Recall={m['recall']}%  F1={m['f1']}%  Specificity={m['specificity']}%")
        print(f"    TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")

        rows.append({"granularity":"monthly","split":"REFIT zero-shot",
                     "appliance":appliance,**{k:v for k,v in m.items()
                     if k not in ("y_true_bin","y_pred_bin")}})
        plot_cm((m["tp"],m["fp"],m["fn"],m["tn"]),
                appliance,"monthly_refit",OUTPUT_DIR)
    return pd.DataFrame(rows)

# =============================================================================
#  EVAL 3 — WEEKLY INTERNAL
# =============================================================================
def eval_weekly_internal():
    print(f"\n{'='*60}")
    print(f"  EVAL 3: WEEKLY INTERNAL (house-split test houses)")
    print(f"{'='*60}")
    rows = []
    for appliance in ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]:
        artifact = load_weekly_model(appliance)
        if artifact is None:
            print(f"  [SKIP] {appliance}: no weekly model"); continue
        parts = []
        for ds, ds_dir in WEEKLY_DATASET_PATHS.items():
            pattern = WEEKLY_FILE_PATTERNS[ds].format(appliance)
            path    = ds_dir / pattern
            if not path.exists(): continue
            df = pd.read_csv(path)
            df["dataset"]  = ds
            df["_target"]  = pd.to_numeric(df["kwh_total"],errors="coerce")
            df = df[df["_target"]>=0].dropna(subset=["_target"])
            parts.append(df)
        if not parts: continue
        df_all = pd.concat(parts,ignore_index=True)
        _, test_df = house_split(df_all)
        if len(test_df)==0: continue

        preds = predict_kwh(artifact, test_df.copy())
        if preds is None: continue
        y     = test_df["_target"].values.astype(np.float32)
        thresh= WEEKLY_ON_THRESH[appliance]
        m     = classification_metrics(y, preds, thresh)
        if m is None: continue

        print(f"\n  {appliance} (weekly, house-split test):")
        print(f"    N={m['n_total']}  ON={m['n_on']} ({m['pct_on']}%)  "
              f"OFF={m['n_off']}")
        print(f"    Accuracy={m['accuracy']}%  Precision={m['precision']}%  "
              f"Recall={m['recall']}%  F1={m['f1']}%  Specificity={m['specificity']}%")
        print(f"    TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")

        rows.append({"granularity":"weekly","split":"house-split internal",
                     "appliance":appliance,**{k:v for k,v in m.items()
                     if k not in ("y_true_bin","y_pred_bin")}})
        plot_cm((m["tp"],m["fp"],m["fn"],m["tn"]),
                appliance,"weekly_internal",OUTPUT_DIR)
    return pd.DataFrame(rows)

# =============================================================================
#  EVAL 4 — WEEKLY REFIT ZERO-SHOT
# =============================================================================
def eval_weekly_refit():
    print(f"\n{'='*60}")
    print(f"  EVAL 4: WEEKLY REFIT ZERO-SHOT")
    print(f"{'='*60}")
    rows = []
    for appliance in ["FRIDGE","WASHING_MACHINE"]:
        artifact = load_weekly_model(appliance)
        if artifact is None: continue
        path = REFIT_WEEKLY_CSV.get(appliance)
        if path is None or not path.exists():
            print(f"  [SKIP] {appliance}: no weekly REFIT CSV"); continue
        df = pd.read_csv(path)
        df["_target"] = pd.to_numeric(df["kwh_total"],errors="coerce")
        df = df[df["_target"]>=0].dropna(subset=["_target"])
        if appliance=="FRIDGE":
            df = df[~df["house_id"].isin(FRIDGE_OUTLIERS)]

        preds = predict_kwh(artifact, df.copy())
        if preds is None: continue
        y     = df["_target"].values.astype(np.float32)
        thresh= WEEKLY_ON_THRESH[appliance]
        m     = classification_metrics(y, preds, thresh)
        if m is None: continue

        print(f"\n  {appliance} (weekly REFIT):")
        print(f"    N={m['n_total']}  ON={m['n_on']} ({m['pct_on']}%)  "
              f"OFF={m['n_off']}")
        print(f"    Accuracy={m['accuracy']}%  Precision={m['precision']}%  "
              f"Recall={m['recall']}%  F1={m['f1']}%  Specificity={m['specificity']}%")
        print(f"    TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")

        rows.append({"granularity":"weekly","split":"REFIT zero-shot",
                     "appliance":appliance,**{k:v for k,v in m.items()
                     if k not in ("y_true_bin","y_pred_bin")}})
        plot_cm((m["tp"],m["fp"],m["fn"],m["tn"]),
                appliance,"weekly_refit",OUTPUT_DIR)
    return pd.DataFrame(rows)

# =============================================================================
#  SUMMARY PLOT — bar chart of F1 across all evals
# =============================================================================
def plot_summary(df_all):
    if len(df_all)==0: return
    fig, axes = plt.subplots(1, 2, figsize=(14,6))
    fig.suptitle("Appliance On/Off Classification — F1 Score Across Evaluations",
                 fontsize=13, fontweight="bold")

    for ax, gran in zip(axes, ["monthly","weekly"]):
        sub = df_all[df_all["granularity"]==gran]
        if len(sub)==0:
            ax.set_visible(False); continue
        pivoted = sub.pivot_table(index="appliance",
                                   columns="split", values="f1",
                                   aggfunc="first")
        x      = np.arange(len(pivoted))
        width  = 0.35
        colors = ["#3498db","#e74c3c","#2ecc71"]
        for i,(col) in enumerate(pivoted.columns):
            vals = pivoted[col].fillna(0).values
            bars = ax.bar(x + i*width - width/2, vals, width,
                          label=col, color=colors[i%len(colors)],
                          edgecolor="white", alpha=0.85)
            for bar,v in zip(bars,vals):
                if v>0:
                    ax.text(bar.get_x()+bar.get_width()/2,
                            bar.get_height()+0.5,
                            f"{v:.0f}%", ha="center", va="bottom",
                            fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(pivoted.index, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("F1 Score (%)", fontsize=10)
        ax.set_title(f"{gran.capitalize()} granularity", fontsize=11)
        ax.set_ylim(0,115)
        ax.axhline(70,color="green",ls="--",lw=0.8,label="70% target")
        ax.legend(fontsize=8)
        ax.grid(axis="y",alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR/"classification_f1_summary.png",dpi=150)
    plt.close(fig)
    print(f"\n  [PLOT] classification_f1_summary.png")

# =============================================================================
#  MAIN
# =============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  APPLIANCE ON/OFF CLASSIFICATION EVALUATION")
    print(f"  Monthly threshold: >0.5 kWh = ON")
    print(f"  Weekly threshold:  >0.125 kWh = ON")
    print(f"{'='*65}")

    all_parts = []

    df1 = eval_monthly_internal()
    if len(df1)>0: all_parts.append(df1)

    df2 = eval_monthly_refit()
    if len(df2)>0: all_parts.append(df2)

    df3 = eval_weekly_internal()
    if len(df3)>0: all_parts.append(df3)

    df4 = eval_weekly_refit()
    if len(df4)>0: all_parts.append(df4)

    if not all_parts:
        print("\n  No results — check model paths."); return

    df_all = pd.concat(all_parts, ignore_index=True)

    # Save individual tables
    for gran, fname in [("monthly","classification_monthly.csv"),
                         ("weekly", "classification_weekly.csv")]:
        sub = df_all[df_all["granularity"]==gran]
        if len(sub)>0:
            sub.to_csv(OUTPUT_DIR/fname, index=False)
            print(f"\n  [SAVED] {fname}")

    # Master summary
    cols = ["granularity","split","appliance","n_total","n_on","pct_on",
            "accuracy","precision","recall","f1","specificity",
            "tp","fp","fn","tn"]
    df_out = df_all[[c for c in cols if c in df_all.columns]]
    df_out.to_csv(OUTPUT_DIR/"classification_summary.csv", index=False)
    print(f"  [SAVED] classification_summary.csv")

    # Print master table
    print(f"\n\n{'='*65}")
    print(f"  CLASSIFICATION SUMMARY")
    print(f"{'='*65}")
    print(f"\n  {'Gran':<8} {'Split':<26} {'Appliance':<22} "
          f"{'Acc':>5} {'Prec':>6} {'Rec':>5} {'F1':>5} {'Spec':>6}")
    print(f"  {'-'*85}")
    for _,row in df_out.iterrows():
        print(f"  {row['granularity']:<8} {row['split']:<26} "
              f"{row['appliance']:<22} "
              f"{str(row['accuracy'])+'%':>5} "
              f"{str(row['precision'])+'%':>6} "
              f"{str(row['recall'])+'%':>5} "
              f"{str(row['f1'])+'%':>5} "
              f"{str(row['specificity'])+'%':>6}")

    plot_summary(df_all)

    print(f"\n{'='*65}")
    print(f"  COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*65}\n")

if __name__ == "__main__":
    run()
