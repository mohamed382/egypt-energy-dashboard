"""
=============================================================================
  WEEKLY REFIT EVALUATION — ZERO-SHOT
  -----------------------------------------------------------------------
  Loads best weekly models (from weekly_model_houses.py) and evaluates
  them on REFIT weekly data — completely unseen during training.

  Appliances: FRIDGE, WASHING_MACHINE (only ones available in REFIT)
  FRIDGE outlier houses excluded: 01, 04, 16, 17, 19

  Output: weekly_results/refit_eval/
            weekly_refit_eval_results.csv
            weekly_refit_eval_perhouse.csv
            weekly_refit_scatter_{APP}.png
            weekly_refit_perhouse_{APP}.png
=============================================================================
"""
import warnings, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch, torch.nn as nn

warnings.filterwarnings("ignore")

HIDDEN_DIMS = [128,64,32]; DROPOUT = 0.3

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

MODELS_DIR  = Path(r"W:\Projects\Grad Project\weekly_results\houses\models")
REFIT_DIR   = Path(r"W:\Projects\Grad Project\weekly_preprocessed\refit")
OUTPUT_DIR  = Path(r"W:\Projects\Grad Project\weekly_results\refit_eval")

REFIT_CSV = {
    "FRIDGE":          REFIT_DIR/"combined_FRIDGE_refit_weekly.csv",
    "WASHING_MACHINE": REFIT_DIR/"combined_WASHING_MACHINE_refit_weekly.csv",
}
FRIDGE_OUTLIERS = {"REFIT_House_01","REFIT_House_04",
                   "REFIT_House_16","REFIT_House_17","REFIT_House_19"}
APPLIANCES = ["FRIDGE","WASHING_MACHINE"]
MAPE_MIN   = 0.1

# Reference monthly scores for comparison table
MONTHLY_F_W30    = {"FRIDGE":66.9,"WASHING_MACHINE":73.0}
MONTHLY_REFIT_W30= {"FRIDGE":64.3,"WASHING_MACHINE":49.7}

def load_model(appliance):
    path = MODELS_DIR/f"{appliance}_weekly_house_split.pkl"
    if not path.exists():
        print(f"  [ERROR] Model not found: {path}"); return None
    with open(path,"rb") as f:
        artifact = pickle.load(f)
    print(f"  Loaded {path.name}  (algo={artifact['algo']}, "
          f"datasets={artifact['datasets']}, features={len(artifact['feat_cols'])})")
    return artifact

def load_refit_weekly(appliance):
    path = REFIT_CSV.get(appliance)
    if path is None or not path.exists():
        print(f"  [ERROR] {path}"); return None
    df = pd.read_csv(path)
    df["_target"] = pd.to_numeric(df["kwh_total"],errors="coerce")
    df = df[df["_target"]>=0].dropna(subset=["_target"])
    if appliance=="FRIDGE":
        before = df["house_id"].nunique()
        df = df[~df["house_id"].isin(FRIDGE_OUTLIERS)]
        print(f"  Outlier exclusion: {before-df['house_id'].nunique()} houses removed")
    print(f"  REFIT {appliance}: {df['house_id'].nunique()} houses, "
          f"{len(df)} weeks, mean={df['_target'].mean():.3f} kWh/week")
    return df

def align_predict(artifact, df):
    feat_cols = artifact["feat_cols"]
    scaler    = artifact["scaler"]
    hm = df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
    df = df.copy()
    if "house_mean_cons" not in df.columns:
        df = df.join(hm, on="house_id")
    for c in feat_cols:
        if c not in df.columns: df[c] = 0.0
    X  = df[feat_cols].fillna(0).values.astype(np.float32)
    Xs = scaler.transform(X)
    algo = artifact.get("algo","lgbm")
    # Note: model not saved in this artifact — re-run is needed
    # This eval script uses the scaler+feat_cols for feature alignment
    # and expects the model to be retrievable. For MLP we need the pkl
    # from the full model save. For now return None if model key missing.
    if "model" not in artifact and "clf" not in artifact and "reg" not in artifact:
        print("  [WARN] Model weights not in artifact — re-save from weekly_model_houses.py")
        return None, df
    if algo == "MLP":
        m = artifact["model"]; m.eval()
        with torch.no_grad():
            preds = np.clip(m(torch.tensor(Xs,dtype=torch.float32)).numpy(),0,None)
    elif algo == "TwoStage-LGBM":
        clf = artifact.get("clf"); reg = artifact["reg"]
        rp  = np.clip(reg.predict(Xs),0,None)
        if clf is None:
            preds = rp
        else:
            prob  = clf.predict_proba(Xs)[:,1]
            preds = np.where(prob>=0.5, rp, 0.0)
    else:
        preds = np.clip(artifact["model"].predict(Xs),0,None)
    return preds, df

def compute_metrics(y_true, y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32),0,None)
    if len(y)==0: return {"w30":None,"mae":None,"med_mape":None,"rmse":None}
    mae  = float(mean_absolute_error(y,yp))
    rmse = float(np.sqrt(mean_squared_error(y,yp)))
    mask = y>=MAPE_MIN
    mmp  = float(np.median(np.abs(y[mask]-yp[mask])/y[mask])*100) \
           if mask.sum()>0 else None
    w30  = float(np.mean(np.abs(y-yp)/np.maximum(y,0.05)<=0.30)*100)
    return {"w30":round(w30,1),"mae":round(mae,4),
            "med_mape":round(mmp,1) if mmp else None,"rmse":round(rmse,4)}

def per_house(df, preds):
    df = df.copy(); df["_pred"] = preds
    rows = []
    for h, grp in df.groupby("house_id"):
        m = compute_metrics(grp["_target"].values, grp["_pred"].values)
        rows.append({"house_id":h,"n_weeks":len(grp),
                     "mean_actual":round(grp["_target"].mean(),3),
                     "mean_pred":round(grp["_pred"].mean(),3),
                     **m})
    return pd.DataFrame(rows).sort_values("house_id")

def plot_scatter(y,yp,appliance,w30,out_dir):
    fig,ax = plt.subplots(figsize=(7,6))
    ax.scatter(y,yp,alpha=0.4,s=15,color="#3498db")
    lim = max(float(y.max()),float(yp.max()))*1.05
    ax.plot([0,lim],[0,lim],"k--",lw=1,label="Perfect")
    ax.plot([0,lim],[0,lim*1.3],color="orange",lw=0.8,linestyle=":",label="+-30%")
    ax.plot([0,lim],[0,lim*0.7],color="orange",lw=0.8,linestyle=":")
    sfx = " (outliers excl.)" if appliance=="FRIDGE" else ""
    ax.set_title(f"{appliance} — REFIT Weekly Zero-Shot{sfx}\nW30%={w30:.1f}%",fontsize=11)
    ax.set_xlabel("Actual kWh/week"); ax.set_ylabel("Predicted kWh/week")
    ax.legend(fontsize=9); ax.set_xlim(0,lim); ax.set_ylim(0,lim)
    plt.tight_layout()
    fig.savefig(out_dir/f"weekly_refit_scatter_{appliance}.png",dpi=150)
    plt.close(fig)

def plot_perhouse(hdf, appliance, out_dir):
    s = hdf.sort_values("w30",ascending=True)
    fig,ax = plt.subplots(figsize=(9,max(4,len(s)*0.45)))
    colors = ["#2ecc71" if v>=70 else "#e67e22" if v>=50 else "#e74c3c"
              for v in s["w30"]]
    bars = ax.barh(s["house_id"],s["w30"],color=colors,edgecolor="white",height=0.6)
    ax.set_xlabel("W30%"); ax.axvline(70,color="green",ls="--",lw=1)
    ax.axvline(50,color="orange",ls="--",lw=1)
    sfx = " (outliers excl.)" if appliance=="FRIDGE" else ""
    ax.set_title(f"{appliance} — Per-House REFIT Weekly W30%{sfx}",fontsize=11)
    ax.set_xlim(0,110)
    for bar,v in zip(bars,s["w30"]):
        ax.text(v+0.5,bar.get_y()+bar.get_height()/2,f"{v:.1f}%",va="center",fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir/f"weekly_refit_perhouse_{appliance}.png",dpi=150)
    plt.close(fig)

def run():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    print(f"\n{'='*65}\n  WEEKLY REFIT EVALUATION — ZERO-SHOT\n{'='*65}\n")
    all_summary=[]; all_perhouse=[]

    for appliance in APPLIANCES:
        print(f"\n{'='*65}\n  {appliance}\n{'='*65}")
        artifact = load_model(appliance)
        if artifact is None: continue
        df = load_refit_weekly(appliance)
        if df is None: continue
        preds, df = align_predict(artifact, df)
        if preds is None:
            print("  [SKIP] model weights missing — re-run weekly_model_houses.py "
                  "with full model save"); continue
        y = df["_target"].values.astype(np.float32)
        m = compute_metrics(y, preds)
        hdf = per_house(df, preds)
        hdf["appliance"] = appliance
        all_perhouse.append(hdf)
        print(f"\n  Overall: W30%={m['w30']}%  MAE={m['mae']} kWh/week  "
              f"MedMAPE={m['med_mape']}%  RMSE={m['rmse']}")
        print(f"\n  {'House':<22} {'Weeks':>5} {'Actual':>8} {'Pred':>8} "
              f"{'W30%':>6} {'MAE':>8}")
        print(f"  {'-'*65}")
        for _,row in hdf.iterrows():
            print(f"  {row['house_id']:<22} {row['n_weeks']:>5} "
                  f"{row['mean_actual']:>8.3f} {row['mean_pred']:>8.3f} "
                  f"{str(row['w30'])+'%':>6} {str(row['mae']):>8}")
        all_summary.append({"appliance":appliance,
                            "refit_houses":df["house_id"].nunique(),
                            "refit_weeks":len(df),"refit_w30":m["w30"],
                            "refit_mae":m["mae"],"refit_med_mape":m["med_mape"]})
        plot_scatter(y,preds,appliance,m["w30"],OUTPUT_DIR)
        plot_perhouse(hdf,appliance,OUTPUT_DIR)

    if all_summary:
        pd.DataFrame(all_summary).to_csv(
            OUTPUT_DIR/"weekly_refit_eval_results.csv",index=False)
    if all_perhouse:
        pd.concat(all_perhouse,ignore_index=True).to_csv(
            OUTPUT_DIR/"weekly_refit_eval_perhouse.csv",index=False)

    # Comparison table
    print(f"\n\n{'='*65}")
    print(f"  WEEKLY vs MONTHLY — REFIT ZERO-SHOT COMPARISON")
    print(f"{'='*65}")
    print(f"\n  {'Appliance':<22} {'Monthly F W30':>14} {'Monthly REFIT':>14} "
          f"{'Weekly REFIT':>13}")
    print(f"  {'-'*65}")
    for row in all_summary:
        ap = row["appliance"]
        print(f"  {ap:<22} {MONTHLY_F_W30.get(ap,0):>13.1f}% "
              f"{MONTHLY_REFIT_W30.get(ap,0):>13.1f}% "
              f"{row['refit_w30']:>12.1f}%")
    print(f"\n{'='*65}\n  COMPLETE  |  Output: {OUTPUT_DIR}\n{'='*65}\n")

if __name__ == "__main__":
    run()
