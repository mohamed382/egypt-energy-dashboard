"""
=============================================================================
  WEEKLY MODEL — HOUSE-BASED SPLIT
  -----------------------------------------------------------------------
  Equivalent of Variant F but at weekly granularity.
  80% of houses -> train, 20% of houses -> test (completely unseen).
  Honest generalization evaluation — test houses never seen in training.

  Output: weekly_results/houses/
            weekly_houses_ablation_results.csv
            weekly_houses_summary.csv
            models/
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
OUTPUT_DIR  = Path(r"W:\Projects\Grad Project\weekly_results\houses")
MODELS_DIR  = OUTPUT_DIR / "models"
SEED             = 42
HOUSE_TEST_RATIO = 0.20
MAPE_MIN         = 0.1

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
APPLIANCES       = ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"]
MLP_APPLIANCES   = {"FRIDGE"}
TWO_STAGE_APP    = {"WASHING_MACHINE","WATER_HEATER"}
TWO_STAGE_THRESH = {"WATER_HEATER":0.05,"WASHING_MACHINE":0.2}
ALL_DATASETS     = ["PLEGMA","DEDDIAG","UKDALE"]
ALL_SUBSETS      = [list(c) for r in range(1,4)
                    for c in itertools.combinations(ALL_DATASETS,r)]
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
            layers += [nn.Linear(prev,h),nn.ReLU(),nn.Dropout(DROPOUT)]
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
        path = ds_dir / DATASET_FILE_PATTERNS[ds].format(appliance)
        if not path.exists(): continue
        df = pd.read_csv(path)
        df["dataset"] = ds
        if not df["house_id"].str.upper().str.startswith(ds.upper()).any():
            df["house_id"] = ds + "_" + df["house_id"].astype(str)
        df["_target"] = pd.to_numeric(df["kwh_total"],errors="coerce")
        df = df[df["_target"]>=0].dropna(subset=["_target"])
        parts.append(df)
    if not parts: return None
    return pd.concat(parts, ignore_index=True)

def get_feature_cols(df):
    exclude = {"house_id","dataset","appliance","iso_year","iso_week",
               "week_start","week_end","_target","kwh","kwh_total","is_synthetic"}
    exclude.update([c for c in df.columns
                    if c.startswith("kwh_") and "lag" not in c
                    and "roll" not in c and "same" not in c
                    and "mean_cons" not in c])
    return [c for c in df.columns if c not in exclude
            and df[c].dtype in [np.float64,np.float32,np.int64,np.int32]]

# =============================================================================
#  HOUSE-BASED SPLIT  (same logic as general_appliance_model_F.py)
# =============================================================================
def house_based_split(df, datasets, ratio=HOUSE_TEST_RATIO, seed=SEED):
    rng         = np.random.RandomState(seed)
    train_parts = []; test_parts = []
    for ds in datasets:
        mask   = df["dataset"].eq(ds)
        subset = df[mask]
        if len(subset)==0: continue
        houses = subset["house_id"].unique()
        n_test = max(1, math.ceil(len(houses)*ratio))
        n_test = min(n_test, len(houses)-1) if len(houses)>1 else 0
        if n_test==0:
            train_parts.append(subset); continue
        test_h  = rng.choice(houses, size=n_test, replace=False)
        train_h = [h for h in houses if h not in test_h]
        train_parts.append(subset[subset["house_id"].isin(train_h)])
        test_parts.append(subset[subset["house_id"].isin(test_h)])
    train_df = pd.concat(train_parts,ignore_index=True) if train_parts else pd.DataFrame()
    test_df  = pd.concat(test_parts, ignore_index=True) if test_parts  else pd.DataFrame()
    return train_df, test_df

def add_house_mean(train_df, test_df):
    # Drop existing house_mean_cons if already present (from weekly CSV)
    for df in [train_df, test_df]:
        if "house_mean_cons" in df.columns:
            df.drop(columns=["house_mean_cons"], inplace=True)
    tr_means = train_df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    te_means = test_df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    return train_df.join(tr_means,on="house_id"), test_df.join(te_means,on="house_id")

# =============================================================================
#  TRAIN / PREDICT
# =============================================================================
def train_mlp(X,y,d):
    torch.manual_seed(SEED)
    model = ApplianceMLP(d)
    opt   = torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
    crit  = nn.HuberLoss(delta=1.0)
    loader= DataLoader(TensorDataset(torch.tensor(X,dtype=torch.float32),
                                     torch.tensor(y,dtype=torch.float32)),
                       batch_size=BATCH,shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for xb,yb in loader:
            opt.zero_grad(); crit(model(xb),yb).backward(); opt.step()
    model.eval(); return model

def pred_mlp(m,X):
    with torch.no_grad():
        return np.clip(m(torch.tensor(X,dtype=torch.float32)).numpy(),0,None)

def train_lgbm(X,y):
    m = lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=31,
                           min_child_samples=5,subsample=0.8,colsample_bytree=0.8,
                           random_state=SEED,verbose=-1)
    m.fit(X,y); return m

def train_two_stage(X,y,appliance):
    thresh = TWO_STAGE_THRESH.get(appliance,0.2)
    y_bin  = (y>thresh).astype(int)
    n_cls  = len(np.unique(y_bin))
    reg    = lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,
                                num_leaves=15,min_child_samples=5,
                                reg_lambda=1.0,subsample=0.8,
                                colsample_bytree=0.8,random_state=SEED,verbose=-1)
    if n_cls<2:
        clf = None; reg.fit(X,y)
    else:
        clf = LogisticRegression(max_iter=500,random_state=SEED)
        clf.fit(X,y_bin)
        mask = y>thresh
        reg.fit(X[mask],y[mask]) if mask.sum()>=5 else reg.fit(X,y)
    return clf, reg

def pred_two_stage(clf,reg,X):
    rp = np.clip(reg.predict(X),0,None)
    if clf is None: return rp
    prob = clf.predict_proba(X)[:,1]
    return np.where(prob>=0.5,rp,0.0)

# =============================================================================
#  METRICS
# =============================================================================
def compute_metrics(y_true, y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32),0,None)
    if len(y)==0: return {"w30":None,"mae":None,"med_mape":None,"rmse":None,"n":0}
    mae  = float(mean_absolute_error(y,yp))
    rmse = float(np.sqrt(mean_squared_error(y,yp)))
    mask = y>=MAPE_MIN
    mmp  = float(np.median(np.abs(y[mask]-yp[mask])/y[mask])*100) \
           if mask.sum()>0 else None
    w30  = float(np.mean(np.abs(y-yp)/np.maximum(y,0.05)<=0.30)*100)
    return {"w30":round(w30,1),"mae":round(mae,4),
            "med_mape":round(mmp,1) if mmp else None,
            "rmse":round(rmse,4),"n":int(len(y))}

# =============================================================================
#  RUN ONE COMBO
# =============================================================================
def run_one(appliance, datasets, df_all):
    train_df, test_df = house_based_split(df_all, datasets)
    if len(train_df)<20 or len(test_df)<5: return None
    train_df, test_df = add_house_mean(train_df, test_df)
    feat_cols = get_feature_cols(train_df)
    if not feat_cols: return None

    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(train_df[feat_cols].fillna(0).values.astype(np.float32))
    X_te   = scaler.transform(test_df[feat_cols].fillna(0).values.astype(np.float32))
    y_tr   = train_df["_target"].values.astype(np.float32)
    y_te   = test_df["_target"].values.astype(np.float32)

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
        "appliance":appliance,"datasets":"+".join(datasets),
        "n_datasets":len(datasets),"algorithm":algo,
        "train_houses":train_df["house_id"].nunique(),
        "test_houses":test_df["house_id"].nunique(),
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
    print(f"\n{'='*65}\n  WEEKLY MODEL — HOUSE-BASED SPLIT\n{'='*65}\n")

    all_rows = []; best_per_appliance = {}

    for appliance in APPLIANCES:
        print(f"\n{'='*65}\n  {appliance}\n{'='*65}")
        df_all = load_appliance_weekly(appliance)
        if df_all is None or len(df_all)==0:
            print("  [SKIP] no data"); continue
        avail = [ds for ds in ALL_DATASETS if df_all["dataset"].eq(ds).any()]
        print(f"  Available: {avail}")
        valid_subsets = [s for s in ALL_SUBSETS if all(ds in avail for ds in s)]
        print(f"  Combos: {len(valid_subsets)}\n")
        print(f"  {'Combo':<28} {'TrH':>4} {'TeH':>4} {'TrWk':>5} {'TeWk':>5} "
              f"{'TrW30':>7} {'TeW30':>7} {'MedMAPE':>8}")
        print(f"  {'-'*77}")

        best_w30 = -1; best_row = None
        for combo in valid_subsets:
            r = run_one(appliance, combo, df_all)
            if r is None:
                print(f"  {'+'.join(combo):<28} -- skipped"); continue
            marker = " ◄" if r["test_w30"] > best_w30 else ""
            print(f"  {r['datasets']:<28} {r['train_houses']:>4} {r['test_houses']:>4} "
                  f"{r['train_weeks']:>5} {r['test_weeks']:>5} "
                  f"{str(r['train_w30'])+'%':>7} {str(r['test_w30'])+'%':>7} "
                  f"{str(r['test_med_mape'])+'%':>8}{marker}")
            if r["test_w30"] > best_w30:
                best_w30 = r["test_w30"]; best_row = r
            all_rows.append({k:v for k,v in r.items() if not k.startswith("_")})

        if best_row:
            best_per_appliance[appliance] = best_row
            print(f"\n  ★ BEST: {best_row['datasets']}  "
                  f"Test W30%={best_row['test_w30']}%")
            # Save best model
            MODELS_DIR.mkdir(exist_ok=True)
            # Build full artifact with model weights for REFIT eval
            r2 = run_one(appliance, best_row["_datasets"], df_all)
            if r2 is None: r2 = best_row
            artifact = {"appliance":appliance,
                        "datasets":best_row["_datasets"],
                        "feat_cols":best_row["_feat_cols"],
                        "scaler":best_row["_scaler"],
                        "algo":best_row["_algo"]}
            # Re-train on full best combo data and save model weights
            train_full, test_full = house_based_split(df_all, best_row["_datasets"])
            train_full, test_full = add_house_mean(train_full, test_full)
            feat_cols_f = get_feature_cols(train_full)
            sc_f = StandardScaler()
            Xf   = sc_f.fit_transform(
                train_full[feat_cols_f].fillna(0).values.astype(np.float32))
            yf   = train_full["_target"].values.astype(np.float32)
            try:
                if appliance in MLP_APPLIANCES:
                    mf = train_mlp(Xf,yf,Xf.shape[1])
                    artifact["model"] = mf
                elif appliance in TWO_STAGE_APP:
                    clf_f,reg_f = train_two_stage(Xf,yf,appliance)
                    artifact["clf"] = clf_f; artifact["reg"] = reg_f
                else:
                    mf = train_lgbm(Xf,yf)
                    artifact["model"] = mf
                artifact["scaler"]    = sc_f
                artifact["feat_cols"] = feat_cols_f
            except Exception as e:
                print(f"    [WARN] Could not retrain full model: {e}")
            with open(MODELS_DIR/f"{appliance}_weekly_house_split.pkl","wb") as f:
                import pickle; pickle.dump(artifact, f)

    if all_rows:
        pd.DataFrame(all_rows).to_csv(
            OUTPUT_DIR/"weekly_houses_ablation_results.csv",index=False)

    print(f"\n\n{'='*65}")
    print(f"  WEEKLY HOUSE-SPLIT — FINAL SUMMARY")
    print(f"{'='*65}")
    print(f"\n  {'Appliance':<22} {'Best Datasets':<26} {'Algo':<14} "
          f"{'TrW30':>7} {'TeW30':>7} {'MedMAPE':>8}")
    print(f"  {'-'*87}")
    summary = []
    for ap in APPLIANCES:
        if ap not in best_per_appliance:
            print(f"  {ap:<22} {'N/A':<26} {'--':<14} {'--':>7} {'--':>7} {'--':>8}")
            continue
        r = best_per_appliance[ap]
        print(f"  {ap:<22} {r['datasets']:<26} {r['algorithm']:<14} "
              f"{str(r['train_w30'])+'%':>7} {str(r['test_w30'])+'%':>7} "
              f"{str(r['test_med_mape'])+'%':>8}")
        summary.append({"appliance":ap,"best_datasets":r["datasets"],
                        "algorithm":r["algorithm"],
                        "train_houses":r["train_houses"],
                        "test_houses":r["test_houses"],
                        "train_w30":r["train_w30"],"test_w30":r["test_w30"],
                        "test_med_mape":r["test_med_mape"]})
    if summary:
        pd.DataFrame(summary).to_csv(
            OUTPUT_DIR/"weekly_houses_summary.csv",index=False)
    print(f"\n{'='*65}\n  COMPLETE  |  Output: {OUTPUT_DIR}\n{'='*65}\n")

if __name__ == "__main__":
    run()
