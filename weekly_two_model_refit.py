"""
=============================================================================
  WEEKLY TWO-MODEL CALIBRATION — REFIT ZERO-SHOT
  -----------------------------------------------------------------------
  Mirrors refit_two_model.py exactly but at weekly granularity.

  Model 1 (General):  weekly_model_houses.py best models
                      FRIDGE:  DEDDIAG+UKDALE weekly
                      WM:      DEDDIAG weekly

  Model 2 (Corrector): LightGBM trained on REFIT weekly calibration windows
                       Leave-one-house-out cross-validation on REFIT

  Protocol per house:
    Calibration window = first 52 weeks (1 year) sorted chronologically
    Evaluation window  = remaining weeks

  Corrector features (same as monthly version, adapted to weekly):
    gen_pred            raw general model prediction (kWh/week)
    house_mean_actual   mean actual kWh/week over calibration window
    house_mean_pred     mean predicted kWh/week over calibration window
    house_mean_resid    mean residual over calibration window
    house_std_actual    std of actual over calibration window
    house_std_resid     std of residuals over calibration window
    house_cv            coefficient of variation
    house_bias_ratio    relative systematic error
    calib_trend_slope   linear slope of actual over calibration window
    week_of_year        ISO week number (1-52, seasonality)
    is_summer           season flag
    is_winter           season flag
    bias_corrected_pred naive bias-corrected prediction

  Comparison table:
    FRIDGE:          House-split W30% | Zero-shot | Bias-corr | Two-model
    WM:              House-split W30% | Zero-shot | Bias-corr | Two-model

  OUTPUT -> weekly_results/two_model/
    weekly_two_model_results.csv
    weekly_two_model_perhouse.csv
    weekly_two_model_scatter_{APP}.png
    weekly_two_model_perhouse_{APP}.png
=============================================================================
"""
import warnings, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import torch, torch.nn as nn

warnings.filterwarnings("ignore")

# =============================================================================
#  MLP CLASS
# =============================================================================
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

# =============================================================================
#  CONFIG
# =============================================================================
BASE        = Path(r"W:\Projects\Grad Project")
MODELS_DIR  = BASE / "weekly_results" / "houses" / "models"
REFIT_DIR   = BASE / "weekly_preprocessed" / "refit"
OUTPUT_DIR  = BASE / "weekly_results" / "two_model"

REFIT_CSV = {
    "FRIDGE":          REFIT_DIR / "combined_FRIDGE_refit_weekly.csv",
    "WASHING_MACHINE": REFIT_DIR / "combined_WASHING_MACHINE_refit_weekly.csv",
}

FRIDGE_OUTLIERS = {
    "REFIT_House_01","REFIT_House_04",
    "REFIT_House_16","REFIT_House_17","REFIT_House_19",
}

CALIB_WEEKS  = 52      # 1 year of weekly calibration (vs 12 months)
MAPE_MIN     = 0.1     # weekly kWh threshold
APPLIANCES   = ["FRIDGE","WASHING_MACHINE"]

# Reference scores for comparison table
WEEKLY_HOUSE_W30  = {"FRIDGE":92.3, "WASHING_MACHINE":85.7}
WEEKLY_REFIT_W30  = {"FRIDGE":77.1, "WASHING_MACHINE":73.8}
MONTHLY_REFIT_W30 = {"FRIDGE":64.3, "WASHING_MACHINE":49.7}

LGBM_PARAMS = {
    "n_estimators":200,"learning_rate":0.05,"num_leaves":8,
    "min_child_samples":3,"subsample":0.8,"colsample_bytree":0.8,
    "reg_lambda":2.0,"random_state":42,"verbose":-1,
}

FEAT_NAMES = [
    "gen_pred","house_mean_actual","house_mean_pred",
    "house_mean_resid","house_std_actual","house_std_resid",
    "house_cv","house_bias_ratio","calib_trend_slope",
    "week_of_year","is_summer","is_winter","bias_corrected_pred",
]

# =============================================================================
#  LOAD MODEL
# =============================================================================
def load_model(appliance):
    path = MODELS_DIR / f"{appliance}_weekly_house_split.pkl"
    if not path.exists():
        print(f"  [ERROR] {path}"); return None
    with open(path,"rb") as f:
        artifact = pickle.load(f)
    print(f"  Loaded {path.name}  "
          f"(algo={artifact.get('algo','?')}, "
          f"datasets={artifact.get('datasets','?')}, "
          f"features={len(artifact.get('feat_cols',[]))})")
    return artifact

# =============================================================================
#  LOAD REFIT WEEKLY
# =============================================================================
def load_refit(appliance):
    path = REFIT_CSV[appliance]
    if not path.exists():
        print(f"  [ERROR] {path}"); return None
    df = pd.read_csv(path)
    df["_target"] = pd.to_numeric(df["kwh_total"],errors="coerce")
    df = df[df["_target"]>=0].dropna(subset=["_target"])
    df = df.sort_values(["house_id","iso_year","iso_week"]).reset_index(drop=True)
    if appliance=="FRIDGE":
        before = df["house_id"].nunique()
        df = df[~df["house_id"].isin(FRIDGE_OUTLIERS)]
        print(f"  Outlier exclusion: {before-df['house_id'].nunique()} removed")
    print(f"  REFIT {appliance}: {df['house_id'].nunique()} houses, "
          f"{len(df)} weeks")
    return df

# =============================================================================
#  GENERAL MODEL PREDICT
# =============================================================================
def predict_general(artifact, df):
    feat_cols = artifact["feat_cols"]
    scaler    = artifact["scaler"]
    df = df.copy()
    # Add house_mean_cons from this df's own data
    if "house_mean_cons" not in df.columns or df["house_mean_cons"].isna().all():
        hm = df.groupby("house_id")["_target"].mean().rename("house_mean_cons")
        df = df.drop(columns=["house_mean_cons"],errors="ignore").join(hm,on="house_id")
    for c in feat_cols:
        if c not in df.columns: df[c] = 0.0
    X  = df[feat_cols].fillna(0).values.astype(np.float32)
    Xs = scaler.transform(X)
    algo = artifact.get("algo","lgbm")
    if algo=="MLP":
        m = artifact["model"]; m.eval()
        with torch.no_grad():
            return np.clip(m(torch.tensor(Xs,dtype=torch.float32)).numpy(),0,None)
    elif algo=="TwoStage-LGBM":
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
#  BUILD CORRECTOR FEATURES
# =============================================================================
def build_features(calib_actual, calib_pred, eval_pred, eval_df, n_calib=None):
    ca = np.array(calib_actual[:n_calib] if n_calib else calib_actual, dtype=float)
    cp = np.array(calib_pred[:n_calib]   if n_calib else calib_pred,   dtype=float)
    hma  = float(np.mean(ca))
    hmp  = float(np.mean(cp))
    hmr  = float(np.mean(ca-cp))
    hsa  = float(np.std(ca))
    hsr  = float(np.std(ca-cp))
    hcv  = (hsa/hma*100) if hma>0.1 else 0.0
    hbr  = (hmr/hmp)     if hmp>0.1 else 0.0
    slope,_ = np.polyfit(np.arange(len(ca),dtype=float),ca,1) \
              if len(ca)>2 else (0.0, 0.0)
    rows = []
    for i,p in enumerate(eval_pred):
        row = eval_df.iloc[i]
        woy = int(row["iso_week"])   if "iso_week"  in eval_df.columns else 0
        isu = int(row["is_summer"])  if "is_summer" in eval_df.columns else 0
        isw = int(row["is_winter"])  if "is_winter" in eval_df.columns else 0
        rows.append([float(p),hma,hmp,hmr,hsa,hsr,hcv,hbr,slope,
                     float(woy),float(isu),float(isw),float(p)+hmr])
    return np.array(rows,dtype=np.float32)

# =============================================================================
#  METRICS
# =============================================================================
def metrics(y_true,y_pred):
    y  = np.array(y_true,  dtype=np.float32)
    yp = np.clip(np.array(y_pred, dtype=np.float32),0,None)
    if len(y)==0:
        return {"w30":None,"mae":None,"med_mape":None,"rmse":None}
    mae  = float(mean_absolute_error(y,yp))
    rmse = float(np.sqrt(mean_squared_error(y,yp)))
    mask = y>=MAPE_MIN
    mmp  = float(np.median(np.abs(y[mask]-yp[mask])/y[mask])*100) \
           if mask.sum()>0 else None
    w30  = float(np.mean(np.abs(y-yp)/np.maximum(y,0.05)<=0.30)*100)
    return {"w30":round(w30,1),"mae":round(mae,4),
            "med_mape":round(mmp,1) if mmp else None,"rmse":round(rmse,4)}

# =============================================================================
#  LEAVE-ONE-HOUSE-OUT CV
# =============================================================================
def run_loho(appliance, df, artifact):
    houses  = sorted(df["house_id"].unique())
    rows    = []
    all_y_raw=[]; all_p_raw=[]
    all_y_two=[]; all_p_two=[]

    print(f"\n  Leave-one-house-out CV ({len(houses)} folds):")
    print(f"  {'House':<22} {'CalWk':>5} {'EvalWk':>6} "
          f"{'RawW30':>8} {'TwoModW30':>10} {'Delta':>7} "
          f"{'RawMAE':>8} {'2ModMAE':>8}")
    print(f"  {'-'*84}")

    for k_house in houses:
        k_df  = df[df["house_id"]==k_house].sort_values(["iso_year","iso_week"])
        n_tot = len(k_df)
        nc    = min(CALIB_WEEKS, n_tot-1)
        ne    = n_tot - nc
        if ne < 1: continue

        k_cal = k_df.iloc[:nc].copy()
        k_ev  = k_df.iloc[nc:].copy()
        y_k   = k_ev["_target"].values.astype(np.float32)

        p_k_cal = predict_general(artifact, k_cal.copy())
        p_k_ev  = predict_general(artifact, k_ev.copy())
        if p_k_cal is None or p_k_ev is None: continue

        # Build corrector training data from all other houses
        Xtr,ytr = [],[]
        for th in houses:
            if th==k_house: continue
            t_df = df[df["house_id"]==th].sort_values(["iso_year","iso_week"])
            nt   = len(t_df)
            ntc  = min(CALIB_WEEKS, nt-1)
            nte  = nt - ntc
            if nte<1: continue
            t_cal = t_df.iloc[:ntc].copy()
            t_ev  = t_df.iloc[ntc:].copy()
            p_tc  = predict_general(artifact, t_cal.copy())
            p_te  = predict_general(artifact, t_ev.copy())
            if p_tc is None or p_te is None: continue
            Xc = build_features(
                t_cal["_target"].values, p_tc, p_te,
                t_ev.reset_index(drop=True), ntc)
            Xtr.append(Xc)
            ytr.append(t_ev["_target"].values.astype(np.float32))

        if not Xtr: continue
        corrector = lgb.LGBMRegressor(**LGBM_PARAMS)
        corrector.fit(np.vstack(Xtr), np.concatenate(ytr))

        Xke = build_features(
            k_cal["_target"].values, p_k_cal, p_k_ev,
            k_ev.reset_index(drop=True), nc)
        p_k_two = np.clip(corrector.predict(Xke),0,None)

        # Bias correction (for comparison)
        bias      = float(np.mean(k_cal["_target"].values - p_k_cal))
        p_k_bias  = np.clip(p_k_ev + bias,0,None)

        m_raw  = metrics(y_k, p_k_ev)
        m_two  = metrics(y_k, p_k_two)
        delta  = (m_two["w30"] or 0) - (m_raw["w30"] or 0)

        print(f"  {k_house:<22} {nc:>5} {ne:>6} "
              f"{str(m_raw['w30'])+'%':>8} {str(m_two['w30'])+'%':>10} "
              f"{delta:>+6.1f}%  {str(m_raw['mae']):>8} {str(m_two['mae']):>8}")

        rows.append({
            "house_id":     k_house,
            "calib_weeks":  nc,
            "eval_weeks":   ne,
            "eval_w30_raw": m_raw["w30"],
            "eval_w30_two": m_two["w30"],
            "eval_mae_raw": m_raw["mae"],
            "eval_mae_two": m_two["mae"],
            "eval_med_mape_raw": m_raw["med_mape"],
            "eval_med_mape_two": m_two["med_mape"],
            "delta_w30":    round(delta,1),
        })
        all_y_raw.extend(y_k.tolist()); all_p_raw.extend(p_k_ev.tolist())
        all_y_two.extend(y_k.tolist()); all_p_two.extend(p_k_two.tolist())

    house_df    = pd.DataFrame(rows)
    overall_raw = metrics(np.array(all_y_raw), np.array(all_p_raw))
    overall_two = metrics(np.array(all_y_two), np.array(all_p_two))
    return house_df, overall_raw, overall_two, \
           np.array(all_y_two), np.array(all_p_two)

# =============================================================================
#  PLOTS
# =============================================================================
def plot_scatter(y,yp,appliance,w30_raw,w30_two,out_dir):
    fig,ax = plt.subplots(figsize=(7,6))
    ax.scatter(y,yp,alpha=0.4,s=12,color="#8e44ad")
    lim = max(float(y.max()),float(yp.max()))*1.05
    ax.plot([0,lim],[0,lim],"k--",lw=1,label="Perfect")
    ax.plot([0,lim],[0,lim*1.3],color="orange",lw=0.8,linestyle=":")
    ax.plot([0,lim],[0,lim*0.7],color="orange",lw=0.8,linestyle=":",
            label="+-30% band")
    sfx = " (outliers excl.)" if appliance=="FRIDGE" else ""
    ax.set_title(f"{appliance} — Weekly Two-Model REFIT{sfx}\n"
                 f"Raw={w30_raw:.1f}%  Two-Model={w30_two:.1f}%",fontsize=11)
    ax.set_xlabel("Actual kWh/week"); ax.set_ylabel("Predicted kWh/week")
    ax.legend(fontsize=9); ax.set_xlim(0,lim); ax.set_ylim(0,lim)
    plt.tight_layout()
    fig.savefig(out_dir/f"weekly_two_model_scatter_{appliance}.png",dpi=150)
    plt.close(fig)
    print(f"  [PLOT] weekly_two_model_scatter_{appliance}.png")

def plot_per_house(house_df,appliance,out_dir):
    s     = house_df.sort_values("eval_w30_raw",ascending=True)
    x     = np.arange(len(s)); width = 0.38
    fig,ax = plt.subplots(figsize=(11,max(4,len(s)*0.55)))
    ax.barh(x-width/2, s["eval_w30_raw"], width,
            color="#e74c3c",label="Raw (no calib)",edgecolor="white")
    ax.barh(x+width/2, s["eval_w30_two"], width,
            color="#8e44ad",label="Two-model corrector",edgecolor="white")
    ax.set_yticks(x); ax.set_yticklabels(s["house_id"],fontsize=9)
    ax.set_xlabel("W30% (evaluation window)",fontsize=12)
    sfx = " (outliers excl.)" if appliance=="FRIDGE" else ""
    ax.set_title(f"{appliance} — Weekly REFIT: Raw vs Two-Model{sfx}",fontsize=12)
    ax.set_xlim(0,115)
    ax.axvline(70,color="navy",ls="--",lw=1,label="70%")
    ax.axvline(50,color="steelblue",ls="--",lw=1,label="50%")
    ax.legend(fontsize=9,loc="lower right")
    for i,(_,row) in enumerate(s.iterrows()):
        for val,offset in [(row["eval_w30_raw"],-width),(row["eval_w30_two"],width)]:
            ax.text(val+0.5,i+offset,f"{val:.0f}%",va="center",fontsize=8)
    plt.tight_layout()
    fig.savefig(out_dir/f"weekly_two_model_perhouse_{appliance}.png",dpi=150)
    plt.close(fig)
    print(f"  [PLOT] weekly_two_model_perhouse_{appliance}.png")

# =============================================================================
#  MAIN
# =============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    print(f"\n{'='*70}")
    print(f"  WEEKLY TWO-MODEL CALIBRATION — REFIT")
    print(f"  Model 1: General weekly (DEDDIAG+UKDALE / DEDDIAG)")
    print(f"  Model 2: LightGBM corrector on REFIT weekly calib windows")
    print(f"  Calibration window: first {CALIB_WEEKS} weeks per house")
    print(f"  Evaluation: Leave-one-house-out on REFIT")
    print(f"{'='*70}\n")

    all_summary=[]; all_per_house=[]

    for appliance in APPLIANCES:
        print(f"\n{'='*70}\n  {appliance}\n{'='*70}")
        artifact = load_model(appliance)
        if artifact is None: continue
        df = load_refit(appliance)
        if df is None: continue

        house_df,ov_raw,ov_two,y_all,p_two = run_loho(appliance,df,artifact)
        house_df["appliance"] = appliance
        all_per_house.append(house_df)

        n_imp = (house_df["delta_w30"]>0).sum()
        n_unc = (house_df["delta_w30"]==0).sum()
        n_deg = (house_df["delta_w30"]<0).sum()

        print(f"\n  Overall results (evaluation windows):")
        print(f"    Houses     : {len(house_df)}")
        print(f"    Improved   : {n_imp}  Unchanged: {n_unc}  Degraded: {n_deg}")
        print(f"")
        print(f"    {'Metric':<12} {'Raw':>10} {'Two-Model':>11} {'Delta':>9}")
        print(f"    {'-'*45}")
        for name,rv,tv,unit in [
            ("W30%",   ov_raw["w30"],    ov_two["w30"],    "%"),
            ("MAE",    ov_raw["mae"],    ov_two["mae"],    " kWh/wk"),
            ("MedMAPE",ov_raw["med_mape"],ov_two["med_mape"],"%"),
            ("RMSE",   ov_raw["rmse"],   ov_two["rmse"],   " kWh/wk"),
        ]:
            if rv is not None and tv is not None:
                d    = tv-rv; sign = "+" if d>=0 else ""
                print(f"    {name:<12} {str(rv)+unit:>10} "
                      f"{str(tv)+unit:>11}  {sign}{d:.2f}{unit}")

        all_summary.append({
            "appliance":          appliance,
            "calib_weeks":        CALIB_WEEKS,
            "houses_evaluated":   len(house_df),
            "n_improved":         int(n_imp),
            "n_degraded":         int(n_deg),
            "weekly_house_w30":   WEEKLY_HOUSE_W30.get(appliance),
            "weekly_refit_w30":   WEEKLY_REFIT_W30.get(appliance),
            "monthly_refit_w30":  MONTHLY_REFIT_W30.get(appliance),
            "raw_eval_w30":       ov_raw["w30"],
            "two_model_w30":      ov_two["w30"],
            "raw_eval_mae":       ov_raw["mae"],
            "two_model_mae":      ov_two["mae"],
        })

        plot_scatter(y_all,p_two,appliance,ov_raw["w30"],ov_two["w30"],OUTPUT_DIR)
        plot_per_house(house_df,appliance,OUTPUT_DIR)

    # Save
    if all_summary:
        pd.DataFrame(all_summary).to_csv(
            OUTPUT_DIR/"weekly_two_model_results.csv",index=False)
        print(f"\n[SAVED] weekly_two_model_results.csv")
    if all_per_house:
        pd.concat(all_per_house,ignore_index=True).to_csv(
            OUTPUT_DIR/"weekly_two_model_perhouse.csv",index=False)
        print(f"[SAVED] weekly_two_model_perhouse.csv")

    # Final comparison table
    print(f"\n\n{'='*70}")
    print(f"  COMPLETE WEEKLY CALIBRATION COMPARISON")
    print(f"{'='*70}")
    print(f"\n  {'Appliance':<22} {'WkHouseW30':>11} {'WkREFIT':>8} "
          f"{'MonthREFIT':>11} {'WkTwoModel':>11}")
    print(f"  {'-'*67}")
    for row in all_summary:
        ap  = row["appliance"]
        sfx = " *out excl." if ap=="FRIDGE" else ""
        print(f"  {ap:<22} "
              f"{row['weekly_house_w30']:>10.1f}% "
              f"{row['weekly_refit_w30']:>7.1f}% "
              f"{row['monthly_refit_w30']:>10.1f}% "
              f"{row['two_model_w30']:>10.1f}%{sfx}")

    print(f"\n  Legend:")
    print(f"    WkHouseW30  = Weekly house-split internal score")
    print(f"    WkREFIT     = Weekly zero-shot (no calibration)")
    print(f"    MonthREFIT  = Monthly zero-shot (for reference)")
    print(f"    WkTwoModel  = Weekly two-model corrector (LOHO-CV eval window)")
    print(f"\n{'='*70}")
    print(f"  COMPLETE  |  Output: {OUTPUT_DIR}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    run()
