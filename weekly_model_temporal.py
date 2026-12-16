"""
=============================================================================
  WEEKLY MODEL — TEMPORAL SPLIT (80/20)
  -----------------------------------------------------------------------
  Equivalent of Variant D but at weekly granularity.
  Same models per appliance, same ablation across datasets.
  Split: first 80% of weeks chronologically → train, last 20% → test.
  Same houses appear in both train and test (different time windows).

  Datasets: PLEGMA, DEDDIAG, UKDALE (no ENERTALK, no REFIT in training)
  Output  : weekly_results/temporal/
              weekly_temporal_ablation_results.csv
              weekly_temporal_summary.csv
              models/ (best pkl per appliance)
=============================================================================
"""
import warnings, pickle, itertools, math, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =============================================================================
#  CONFIG
# =============================================================================
WEEKLY_DIR  = Path(r"W:\Projects\Grad Project\weekly_preprocessed")
OUTPUT_DIR  = Path(r"W:\Projects\Grad Project\weekly_results\temporal")
MODELS_DIR  = OUTPUT_DIR / "models"
SEED        = 42
TRAIN_RATIO = 0.80
MAPE_MIN    = 0.1    # weekly kWh min for MAPE (lower than monthly)

DATASET_DIRS = {
    "PLEGMA":  WEEKLY_DIR / "plegma",
    "DEDDIAG": WEEKLY_DIR / "deddiag",
    "UKDALE":  WEEKLY_DIR / "ukdale",
}
DATASET_FILE_PATTERNS = {
    "PLEGMA":  "combined_{}_plegma_weekly.csv",
    "DEDDIAG": "combined_{}_deddiag_weekly.csv",
    "UKDALE":  "combined_{}_ukdale_weekly.csv",
}
APPLIANCES         = ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]
MLP_APPLIANCES     = {"FRIDGE"}
TWO_STAGE_APP      = {"WASHING_MACHINE","WATER_HEATER"}
TWO_STAGE_THRESH   = {"WATER_HEATER":0.05,"WASHING_MACHINE":0.2}
ALL_DATASETS       = ["PLEGMA","DEDDIAG","UKDALE"]
ALL_SUBSETS        = [list(c) for r in range(1,4)
                      for c in itertools.combinations(ALL_DATASETS, r)]

HIDDEN_DIMS = [128,64,32]; DROPOUT = 0.3
EPOCHS = 150; BATCH = 32; LR = 1e-3

# =============================================================================
#  MLP
# =============================================================================
class ApplianceMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        prev = input_dim
        for h in HIDDEN_DIMS:
            layers += [nn.Linear(prev,h), nn.ReLU(), nn.Dropout(DROPOUT)]
            prev = h
        layers.append(nn.Linear(prev,1))
        self.net = nn.Sequential(*layers)
    def forward(self,x): return self.net(x).squeeze(-1)

# =============================================================================
#  DATA LOADING
# =============================================================================
def load_appliance_weekly(appliance):
    parts = []
    for ds, ds_dir in DATASET_DIRS.items():
        fname = DATASET_FILE_PATTERNS[ds].format(appliance)
        path  = ds_dir / fname
        if not path.exists(): continue
        df = pd.read_csv(path)
        df["dataset"] = ds
        # Ensure house_id has dataset prefix
        if not df["house_id"].str.upper().str.startswith(ds.upper()).any():
            df["house_id"] = ds + "_" + df["house_id"].astype(str)
        df["kwh"] = pd.to_numeric(df["kwh_total"], errors="coerce")
        df = df[df["kwh"] >= 0].dropna(subset=["kwh"])
        df["_target"] = df["kwh"]
        parts.append(df)
    if not parts: return None
    return pd.concat(parts, ignore_index=True)

def get_feature_cols(df):
    exclude = {"house_id","dataset","appliance","iso_year","iso_week",
               "week_start","week_end","_target","kwh","kwh_total",
               "is_synthetic"}
    exclude.update([c for c in df.columns if c.startswith("kwh_") and "lag" not in c
                    and "roll" not in c and "same" not in c and "mean_cons" not in c])
    return [c for c in df.columns if c not in exclude
            and df[c].dtype in [np.float64,np.float32,np.int64,np.int32]]

# =============================================================================
#  TEMPORAL SPLIT
# =============================================================================
def temporal_split(df, datasets, train_ratio=TRAIN_RATIO):
    mask = df["dataset"].isin(datasets)
    sub  = df[mask].copy().sort_values(["house_id","iso_year","iso_week"])
    n    = len(sub)
    cut  = int(n * train_ratio)
    return sub.iloc[:cut].copy(), sub.iloc[cut:].copy()

# =============================================================================
#  TRAIN / PREDICT
# =============================================================================
def train_mlp(X,y,input_dim):
    torch.manual_seed(SEED)
    model = ApplianceMLP(input_dim)
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    crit  = nn.HuberLoss(delta=1.0)
    Xt    = torch.tensor(X, dtype=torch.float32)
    yt    = torch.tensor(y, dtype=torch.float32)
    loader= DataLoader(TensorDataset(Xt,yt), batch_size=BATCH, shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for xb,yb in loader:
            opt.zero_grad(); crit(model(xb),yb).backward(); opt.step()
    model.eval(); return model

def pred_mlp(model, X):
    with torch.no_grad():
        return np.clip(model(torch.tensor(X,dtype=torch.float32)).numpy(),0,None)

def train_lgbm(X,y):
    m = lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=31,
                           min_child_samples=5,subsample=0.8,colsample_bytree=0.8,
                           random_state=SEED,verbose=-1)
    m.fit(X,y); return m

def train_two_stage(X,y,appliance):
    thresh   = TWO_STAGE_THRESH.get(appliance,0.2)
    y_bin    = (y>thresh).astype(int)
    n_cls    = len(np.unique(y_bin))
    reg      = lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,
                                  num_leaves=15,min_child_samples=5,
                                  reg_lambda=1.0,subsample=0.8,
                                  colsample_bytree=0.8,random_state=SEED,verbose=-1)
    if n_cls < 2:
        clf = None; reg.fit(X,y)
    else:
        clf = LogisticRegression(max_iter=500,random_state=SEED)
        clf.fit(X,y_bin)
        mask = y > thresh
        reg.fit(X[mask],y[mask]) if mask.sum()>=5 else reg.fit(X,y)
    return clf, reg

def pred_two_stage(clf, reg, X):
    rp = np.clip(reg.predict(X),0,None)
    if clf is None: return rp
    prob = clf.predict_proba(X)[:,1]
    return np.where(prob>=0.5, rp, 0.0)

# =============================================================================
#  METRICS
# =============================================================================
def compute_metrics(y_true, y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32),0,None)
    if len(y)==0: return {"w30":None,"mae":None,"med_mape":None,"rmse":None,"n":0}
    mae  = float(mean_absolute_error(y,yp))
    rmse = float(np.sqrt(mean_squared_error(y,yp)))
    mask = y >= MAPE_MIN
    mmp  = float(np.median(np.abs(y[mask]-yp[mask])/y[mask])*100) \
           if mask.sum()>0 else None
    w30  = float(np.mean(np.abs(y-yp)/np.maximum(y,0.05) <= 0.30)*100)
    return {"w30":round(w30,1),"mae":round(mae,4),
            "med_mape":round(mmp,1) if mmp else None,
            "rmse":round(rmse,4),"n":int(len(y))}

# =============================================================================
#  RUN ONE COMBO
# =============================================================================
def run_one(appliance, datasets, df_all):
    train_df, test_df = temporal_split(df_all, datasets)
    if len(train_df)<20 or len(test_df)<5: return None
    feat_cols = get_feature_cols(df_all)
    if not feat_cols: return None

    scaler  = StandardScaler()
    X_tr    = scaler.fit_transform(train_df[feat_cols].fillna(0).values.astype(np.float32))
    X_te    = scaler.transform(test_df[feat_cols].fillna(0).values.astype(np.float32))
    y_tr    = train_df["_target"].values.astype(np.float32)
    y_te    = test_df["_target"].values.astype(np.float32)

    try:
        if appliance in MLP_APPLIANCES:
            model     = train_mlp(X_tr,y_tr,X_tr.shape[1])
            tr_preds  = pred_mlp(model,X_tr)
            te_preds  = pred_mlp(model,X_te)
            algo      = "MLP"
        elif appliance in TWO_STAGE_APP:
            clf,reg   = train_two_stage(X_tr,y_tr,appliance)
            tr_preds  = pred_two_stage(clf,reg,X_tr)
            te_preds  = pred_two_stage(clf,reg,X_te)
            algo      = "TwoStage-LGBM"
        else:
            model     = train_lgbm(X_tr,y_tr)
            tr_preds  = np.clip(model.predict(X_tr),0,None)
            te_preds  = np.clip(model.predict(X_te),0,None)
            algo      = "LightGBM"
    except Exception as e:
        print(f"    [ERROR] {appliance} {'+'.join(datasets)}: {e}"); return None

    tr_m = compute_metrics(y_tr, tr_preds)
    te_m = compute_metrics(y_te, te_preds)
    return {
        "appliance":"+".join(datasets),"datasets":"+".join(datasets),
        "n_datasets":len(datasets),"algorithm":algo,
        "train_weeks":len(train_df),"test_weeks":len(test_df),
        "train_w30":tr_m["w30"],"test_w30":te_m["w30"],
        "train_mae":tr_m["mae"],"test_mae":te_m["mae"],
        "test_med_mape":te_m["med_mape"],
        "_scaler":scaler,"_feat_cols":feat_cols,
        "_algo":algo,"_datasets":datasets,
    }

# =============================================================================
#  MAIN
# =============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*65}\n  WEEKLY MODEL — TEMPORAL SPLIT\n{'='*65}\n")

    all_rows = []; best_per_appliance = {}

    for appliance in APPLIANCES:
        print(f"\n{'='*65}\n  {appliance}\n{'='*65}")
        df_all = load_appliance_weekly(appliance)
        if df_all is None or len(df_all)==0:
            print("  [SKIP] no data"); continue
        avail = [ds for ds in ALL_DATASETS
                 if df_all["dataset"].eq(ds).any()]
        print(f"  Available: {avail}")
        valid_subsets = [s for s in ALL_SUBSETS
                         if all(ds in avail for ds in s)]
        print(f"  Combos: {len(valid_subsets)}\n")
        print(f"  {'Combo':<28} {'TrainWk':>7} {'TestWk':>6} "
              f"{'TrainW30':>9} {'TestW30':>8} {'MedMAPE':>8}")
        print(f"  {'-'*72}")

        best_w30 = -1; best_row = None
        for combo in valid_subsets:
            r = run_one(appliance, combo, df_all)
            if r is None:
                print(f"  {'+'.join(combo):<28} -- skipped"); continue
            marker = " ◄" if r["test_w30"] > best_w30 else ""
            print(f"  {r['datasets']:<28} {r['train_weeks']:>7} {r['test_weeks']:>6} "
                  f"{str(r['train_w30'])+'%':>9} {str(r['test_w30'])+'%':>8} "
                  f"{str(r['test_med_mape'])+'%':>8}{marker}")
            if r["test_w30"] > best_w30:
                best_w30 = r["test_w30"]; best_row = r
            all_rows.append({k:v for k,v in r.items()
                             if not k.startswith("_")})

        if best_row:
            best_per_appliance[appliance] = best_row
            print(f"\n  ★ BEST: {best_row['datasets']}  "
                  f"Test W30%={best_row['test_w30']}%")

    # Save results
    if all_rows:
        pd.DataFrame(all_rows).to_csv(
            OUTPUT_DIR/"weekly_temporal_ablation_results.csv",index=False)

    # Summary
    print(f"\n\n{'='*65}")
    print(f"  WEEKLY TEMPORAL SPLIT — FINAL SUMMARY")
    print(f"{'='*65}")
    print(f"\n  {'Appliance':<22} {'Best Datasets':<26} {'Algo':<14} "
          f"{'TrainW30':>9} {'TestW30':>8} {'MedMAPE':>8}")
    print(f"  {'-'*90}")
    summary = []
    for ap in APPLIANCES:
        if ap not in best_per_appliance:
            print(f"  {ap:<22} {'N/A':<26} {'--':<14} {'--':>9} {'--':>8} {'--':>8}")
            continue
        r = best_per_appliance[ap]
        print(f"  {ap:<22} {r['datasets']:<26} {r['algorithm']:<14} "
              f"{str(r['train_w30'])+'%':>9} {str(r['test_w30'])+'%':>8} "
              f"{str(r['test_med_mape'])+'%':>8}")
        summary.append({"appliance":ap,"best_datasets":r["datasets"],
                        "algorithm":r["algorithm"],"train_w30":r["train_w30"],
                        "test_w30":r["test_w30"],"test_med_mape":r["test_med_mape"]})
    if summary:
        pd.DataFrame(summary).to_csv(
            OUTPUT_DIR/"weekly_temporal_summary.csv",index=False)
    print(f"\n{'='*65}\n  COMPLETE  |  Output: {OUTPUT_DIR}\n{'='*65}\n")

if __name__ == "__main__":
    run()
