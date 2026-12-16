"""
=============================================================================
  COMPREHENSIVE DATA ANALYSIS — SEPARATE HTML REPORT PER DATASET
  ---------------------------------------------------------------
  Datasets:
    PLEGMA   (Greece)      -> preprocessed_data/
    DEDDIAG  (Germany)     -> deddiag_preprocessed/
    ENERTALK (South Korea) -> enertalk_preprocessed/
    UKDALE   (UK)          -> ukdale_preprocessed/
    REFIT    (UK)          -> refit_preprocessed/

  Per-dataset report sections:
    1.  Dataset overview
    2.  Consumption distributions (violin + box)
    3.  Per-house monthly time series
    4.  Seasonality by calendar month
    5.  Consumption heatmap (house x month)
    6.  Temperature analysis (synthetic)
    7.  Humidity analysis (synthetic)
    8.  Within-house variability (CV)
    9.  Zero-consumption months
    10. Outlier / dropped house documentation
    11. Cross-appliance correlation
    12. Full statistical summary per house

  OUTPUT -> W:\\Projects\\Grad Project\\data_analysis\\
    plegma_analysis.html
    deddiag_analysis.html
    enertalk_analysis.html
    ukdale_analysis.html
    refit_analysis.html
=============================================================================
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from scipy import stats
import base64, io

warnings.filterwarnings("ignore")
np.random.seed(42)

# =============================================================================
#  CONFIG
# =============================================================================

BASE       = Path(r"W:\Projects\Grad Project")
OUTPUT_DIR = BASE / "data_analysis"

DATASETS = {
    "PLEGMA": {
        "country": "Greece",
        "color":   "#e74c3c",
        "path":    BASE / "preprocessed_data",
        "files": {
            "FRIDGE":          "combined_FRIDGE.csv",
            "WASHING_MACHINE": "combined_WASHING_MACHINE.csv",
            "WATER_HEATER":    "combined_WATER_HEATER.csv",
            "AC":              "combined_AC.csv",
        },
        "excluded_reason": None,
        "notes": (
            "Primary Greek dataset. Used in training for WATER_HEATER and AC "
            "as the only available source. FRIDGE and WASHING_MACHINE included "
            "in ablation — best combo varied per appliance."
        ),
    },
    "DEDDIAG": {
        "country": "Germany",
        "color":   "#3498db",
        "path":    BASE / "deddiag_preprocessed",
        "files": {
            "FRIDGE":          "combined_FRIDGE_deddiag.csv",
            "WASHING_MACHINE": "combined_WASHING_MACHINE_deddiag.csv",
        },
        "excluded_reason": None,
        "notes": (
            "German dataset. Best single-source dataset for WASHING_MACHINE "
            "in ablation (84% W30% on unseen houses). Combined with PLEGMA "
            "and UK-DALE for best FRIDGE generalization."
        ),
    },
    "ENERTALK": {
        "country": "South Korea",
        "color":   "#2ecc71",
        "path":    BASE / "enertalk_preprocessed",
        "files": {
            "FRIDGE":          "combined_FRIDGE_enertalk.csv",
            "WASHING_MACHINE": "combined_WASHING_MACHINE_enertalk.csv",
        },
        "excluded_reason": (
            "Excluded from all model training. Ablation study confirmed that "
            "Korean behavioral and climatic patterns actively hurt generalization "
            "to European test sets (REFIT). Including ENERTALK degraded FRIDGE "
            "and WASHING_MACHINE performance. Kept here for distribution analysis."
        ),
        "notes": (
            "South Korean dataset. Only dataset excluded entirely from training. "
            "Shown here to illustrate the distribution mismatch vs European datasets "
            "that motivated its exclusion."
        ),
    },
    "UKDALE": {
        "country": "UK",
        "color":   "#9b59b6",
        "path":    BASE / "ukdale_preprocessed",
        "files": {
            "FRIDGE":          "combined_FRIDGE_ukdale.csv",
            "WASHING_MACHINE": "combined_WASHING_MACHINE_ukdale.csv",
            "WATER_HEATER":    "combined_WATER_HEATER_ukdale.csv",
        },
        "excluded_reason": None,
        "notes": (
            "UK dataset. Small house count (2-4 per appliance) limits standalone "
            "usefulness but complements DEDDIAG and PLEGMA in combined training. "
            "WATER_HEATER: all months non-zero (always-on UK boiler systems) — "
            "caused one-class classifier error in two-stage model, fixed by "
            "detecting single-class case and bypassing classifier stage."
        ),
    },
    "REFIT": {
        "country": "UK",
        "color":   "#f39c12",
        "path":    BASE / "refit_preprocessed",
        "files": {
            "FRIDGE":          "combined_FRIDGE_refit.csv",
            "WASHING_MACHINE": "combined_WASHING_MACHINE_refit.csv",
        },
        "excluded_reason": None,
        "notes": (
            "UK held-out benchmark. Never used in training. Used exclusively "
            "for zero-shot generalization evaluation. 5 FRIDGE houses excluded "
            "from evaluation as outliers — documented in Section 10."
        ),
    },
}

REFIT_OUTLIER_HOUSES = {
    "REFIT_House_01", "REFIT_House_04",
    "REFIT_House_16", "REFIT_House_17", "REFIT_House_19",
}
REFIT_OUTLIER_REASON = (
    "These 5 houses were excluded from FRIDGE zero-shot evaluation. "
    "They show systematic underprediction (model predicts 35-43% of actual). "
    "Root cause: suspected multi-appliance fridge configurations — the REFIT "
    "preprocessing summed all fridge-type channels per house, and these houses "
    "likely have 2+ units, producing consumption levels outside the single-fridge "
    "training distribution. Excluded from FRIDGE evaluation only — kept in "
    "WASHING_MACHINE evaluation where they perform normally."
)

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
APPLIANCE_COLORS = {
    "FRIDGE":          "#e74c3c",
    "WASHING_MACHINE": "#3498db",
    "WATER_HEATER":    "#2ecc71",
    "AC":              "#f39c12",
}
DARK_BG  = "#0f1117"
SURFACE  = "#1a1d27"
BORDER   = "#2a2d3a"
TEXT_COL = "#e2e8f0"
MUTED    = "#94a3b8"

# =============================================================================
#  DATA LOADING
# =============================================================================

def load_dataset(ds_name):
    ds_cfg = DATASETS[ds_name]
    base   = ds_cfg["path"]
    result = {}

    for appliance, fname in ds_cfg["files"].items():
        fpath = base / fname
        if not fpath.exists():
            print(f"  [MISSING] {ds_name} {appliance}: {fpath.name}")
            continue
        df = pd.read_csv(fpath)

        if "yearmonth" in df.columns and "year_month" not in df.columns:
            df = df.rename(columns={"yearmonth": "year_month"})
        if "year_month" in df.columns:
            df["year_month"] = df["year_month"].astype(str)
            df = df[df["year_month"].str.match("^[0-9]{4}-[0-9]{2}", na=False)]
            df["month"] = df["year_month"].str[5:7].astype(int)
            df["year"]  = df["year_month"].str[:4].astype(int)

        kwh_col = "kwh_total" if "kwh_total" in df.columns else \
                  next((c for c in df.columns if c.lower() == "kwh"), None)
        if kwh_col is None:
            print(f"  [WARN] No kWh column for {ds_name} {appliance}")
            continue

        df["kwh"] = pd.to_numeric(df[kwh_col], errors="coerce")
        df = df.dropna(subset=["kwh"])
        df = df[df["kwh"] >= 0]
        df["dataset"]   = ds_name
        df["appliance"] = appliance

        result[appliance] = df
        print(f"  {appliance:<20}: {df['house_id'].nunique():>3} houses, "
              f"{len(df):>4} months, mean={df['kwh'].mean():.2f} kWh")

    return result

# =============================================================================
#  UTILS
# =============================================================================

def fig_to_b64(fig, dpi=120):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    enc = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return f'<img src="data:image/png;base64,{enc}" style="max-width:100%;border-radius:6px;margin:12px 0;">'

def set_style(fig, axes_iter):
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes_iter:
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT_COL)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.grid(color=BORDER, alpha=0.4, linewidth=0.5)

def df_to_html(df):
    return df.to_html(index=False, border=0, classes="data-table",
                      na_rep="--", justify="left")

def insight(text, cls=""):
    return f'<div class="insight {cls}">{text}</div>'

# =============================================================================
#  SECTION 1 — OVERVIEW
# =============================================================================

def sec_overview(ds_name, data, ds_cfg):
    rows = []
    for ap, df in data.items():
        h = df["house_id"].nunique()
        m = len(df)
        rows.append({
            "Appliance":        ap.replace("_", " "),
            "Houses":           h,
            "Total Months":     m,
            "Avg Mo/House":     round(m/h, 1) if h else 0,
            "Year Range":       f"{df['year'].min()}-{df['year'].max()}"
                                if "year" in df.columns else "N/A",
            "Mean kWh":         round(df["kwh"].mean(), 2),
            "Std kWh":          round(df["kwh"].std(), 2),
            "Min kWh":          round(df["kwh"].min(), 2),
            "Max kWh":          round(df["kwh"].max(), 2),
            "Zero Mo %":        round((df["kwh"] == 0).mean()*100, 1),
        })
    html = df_to_html(pd.DataFrame(rows))
    html += insight(ds_cfg["notes"])
    excl = ds_cfg.get("excluded_reason")
    if excl:
        html += insight(f"<strong>Excluded from training:</strong> {excl}", "excluded")
    return html

# =============================================================================
#  SECTION 2 — DISTRIBUTIONS
# =============================================================================

def sec_distribution(ds_name, data, color):
    apps  = list(data.keys())
    ncols = min(2, len(apps))
    nrows = (len(apps) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7*ncols, 5*nrows), squeeze=False)
    set_style(fig, axes.flat)
    fig.suptitle(f"{ds_name} — Consumption Distribution",
                 color=TEXT_COL, fontsize=13, fontweight="bold")

    for idx, ap in enumerate(apps):
        ax  = axes[idx//ncols][idx%ncols]
        col = APPLIANCE_COLORS.get(ap, color)
        vals = data[ap]["kwh"].values

        parts = ax.violinplot([vals], positions=[0],
                              showmedians=True, showextrema=True)
        for pc in parts["bodies"]:
            pc.set_facecolor(col); pc.set_alpha(0.45)
        parts["cmedians"].set_color(TEXT_COL)
        for k in ["cmaxes","cmins","cbars"]:
            parts[k].set_color(MUTED)

        bp = ax.boxplot([vals], positions=[0], widths=0.12,
                        patch_artist=True, showfliers=True,
                        flierprops=dict(marker="o", markersize=2,
                                        alpha=0.4, color=col),
                        medianprops=dict(color="white", linewidth=1.5))
        bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(0.8)

        ax.set_xticks([])
        ax.set_ylabel("kWh / month", color=MUTED)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.set_title(
            f"{ap.replace('_',' ')}\n"
            f"n={len(vals)}  median={med:.1f}  "
            f"IQR=[{q1:.1f},{q3:.1f}]  max={vals.max():.1f}",
            color=TEXT_COL, fontsize=9)

    for idx in range(len(apps), nrows*ncols):
        axes[idx//ncols][idx%ncols].set_visible(False)
    plt.tight_layout()
    return fig_to_b64(fig)

# =============================================================================
#  SECTION 3 — PER-HOUSE TIME SERIES
# =============================================================================

def sec_timeseries(ds_name, data, color):
    html = ""
    for ap, df in data.items():
        houses = sorted(df["house_id"].unique())
        ncols  = min(3, len(houses))
        nrows  = (len(houses) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(5*ncols, 3.2*nrows), squeeze=False)
        set_style(fig, axes.flat)
        col = APPLIANCE_COLORS.get(ap, color)
        fig.suptitle(f"{ds_name} — {ap.replace('_',' ')} Monthly per House",
                     color=TEXT_COL, fontsize=11, fontweight="bold")

        for i, house in enumerate(houses):
            ax  = axes[i//ncols][i%ncols]
            hdf = df[df["house_id"]==house].sort_values("year_month")
            x   = range(len(hdf))
            v   = hdf["kwh"].values

            ax.plot(x, v, color=col, linewidth=1.2, alpha=0.9)
            ax.fill_between(x, v, alpha=0.15, color=col)
            ax.axhline(v.mean(), color="white", linewidth=0.6,
                       linestyle="--", alpha=0.5)

            is_out = (ds_name=="REFIT" and ap=="FRIDGE"
                      and house in REFIT_OUTLIER_HOUSES)
            tc     = "#e74c3c" if is_out else TEXT_COL
            short  = house.split("_")[-1]
            suffix = " OUTLIER" if is_out else ""
            ax.set_title(f"{short}{suffix}\nmu={v.mean():.1f} std={v.std():.1f}",
                         color=tc, fontsize=8)
            ax.set_ylabel("kWh", color=MUTED, fontsize=7)

            if "year" in hdf.columns:
                yrs   = hdf["year"].values
                ticks = [j for j in range(len(yrs))
                         if j==0 or yrs[j]!=yrs[j-1]]
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(yrs[j]) for j in ticks],
                                   fontsize=6, rotation=45)
            else:
                ax.set_xticks([])

        for idx in range(len(houses), nrows*ncols):
            axes[idx//ncols][idx%ncols].set_visible(False)
        plt.tight_layout()

        html += f"<h3>{ap.replace('_',' ')}</h3>"
        html += fig_to_b64(fig)

        if ds_name=="REFIT" and ap=="FRIDGE":
            html += insight(
                f"<strong>Outlier houses (shown in red):</strong> "
                f"{', '.join(sorted(REFIT_OUTLIER_HOUSES))}<br>"
                f"{REFIT_OUTLIER_REASON}", "excluded")
    return html

# =============================================================================
#  SECTION 4 — SEASONALITY
# =============================================================================

def sec_seasonality(ds_name, data, color):
    apps  = list(data.keys())
    ncols = min(2, len(apps))
    nrows = (len(apps) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7*ncols, 4*nrows), squeeze=False)
    set_style(fig, axes.flat)
    fig.suptitle(f"{ds_name} — Seasonal Pattern by Calendar Month",
                 color=TEXT_COL, fontsize=13, fontweight="bold")

    for idx, ap in enumerate(apps):
        ax   = axes[idx//ncols][idx%ncols]
        col  = APPLIANCE_COLORS.get(ap, color)
        df   = data[ap]
        mn   = df.groupby("month")["kwh"].mean()
        sd   = df.groupby("month")["kwh"].std().fillna(0)
        mos  = mn.index.tolist()
        vals = mn.values
        sds  = sd.values

        ax.plot(mos, vals, color=col, linewidth=2, marker="o",
                markersize=5, label="Mean kWh")
        ax.fill_between(mos, np.maximum(vals-sds, 0), vals+sds,
                        alpha=0.18, color=col, label="+-1 std")
        ax.set_xticks(range(1,13))
        ax.set_xticklabels(MONTH_NAMES, fontsize=8)
        ax.set_ylabel("Mean kWh", color=MUTED)
        ax.set_title(ap.replace("_"," "), color=TEXT_COL,
                     fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, facecolor=SURFACE, labelcolor=TEXT_COL)

        pk = mos[int(np.argmax(vals))]
        ax.annotate(f"Peak:{MONTH_NAMES[pk-1]}",
                    xy=(pk, vals[np.argmax(vals)]),
                    xytext=(pk+0.4, vals[np.argmax(vals)]*0.93),
                    color=TEXT_COL, fontsize=7,
                    arrowprops=dict(arrowstyle="->", color=MUTED))

    for idx in range(len(apps), nrows*ncols):
        axes[idx//ncols][idx%ncols].set_visible(False)
    plt.tight_layout()
    return fig_to_b64(fig)

# =============================================================================
#  SECTION 5 — HEATMAP
# =============================================================================

def sec_heatmap(ds_name, data):
    html = ""
    cmap = LinearSegmentedColormap.from_list(
        "e", ["#0f1117","#1a4a7a","#3498db","#e74c3c","#fff"])

    for ap, df in data.items():
        pivot = df.pivot_table(index="house_id", columns="month",
                               values="kwh", aggfunc="mean")
        pivot.columns = [MONTH_NAMES[int(m)-1] for m in pivot.columns]
        pivot = pivot.sort_values(pivot.columns.tolist(), ascending=False)

        fig, ax = plt.subplots(figsize=(12, max(3, len(pivot)*0.48)))
        fig.patch.set_facecolor(DARK_BG)
        ax.set_facecolor(DARK_BG)
        im = ax.imshow(pivot.values, aspect="auto", cmap=cmap,
                       interpolation="nearest")
        cb = plt.colorbar(im, ax=ax, shrink=0.7, label="Mean kWh/month")
        cb.ax.yaxis.label.set_color(MUTED)
        cb.ax.tick_params(colors=MUTED)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(list(pivot.columns), fontsize=9, color=MUTED)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(
            [h.replace("_House_","H").replace("_house_","H")
             for h in pivot.index], fontsize=8, color=MUTED)

        vmax = np.nanmax(pivot.values)
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                            fontsize=6.5,
                            color="white" if v > vmax*0.5 else MUTED)

        ax.set_title(
            f"{ds_name} — {ap.replace('_',' ')} "
            f"Mean kWh (House x Calendar Month)",
            color=TEXT_COL, fontsize=10, fontweight="bold", pad=10)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        plt.tight_layout()
        html += f"<h3>{ap.replace('_',' ')}</h3>"
        html += fig_to_b64(fig)
    return html

# =============================================================================
#  SECTION 6 — TEMPERATURE
# =============================================================================

def sec_temperature(ds_name, data, color):
    html = ""
    for ap, df in data.items():
        tcol = "ext_temp_mean"
        if tcol not in df.columns:
            continue
        dv = df[[tcol,"kwh","month","house_id"]].dropna()
        if len(dv) == 0:
            continue
        col = APPLIANCE_COLORS.get(ap, color)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        set_style(fig, axes)
        fig.suptitle(
            f"{ds_name} — {ap.replace('_',' ')} vs Temperature (synthetic)",
            color=TEXT_COL, fontsize=11, fontweight="bold")

        # Scatter per house
        ax = axes[0]
        houses = dv["house_id"].unique()
        hcols  = plt.cm.tab20(np.linspace(0, 1, max(len(houses), 1)))
        for h, hc in zip(houses, hcols):
            sub = dv[dv["house_id"]==h]
            ax.scatter(sub[tcol], sub["kwh"], alpha=0.5, s=18,
                       color=hc, label=h.split("_")[-1])
        x, y = dv[tcol].values, dv["kwh"].values
        if len(x) > 5:
            z  = np.polyfit(x, y, 1)
            xl = np.linspace(x.min(), x.max(), 100)
            ax.plot(xl, np.polyval(z, xl), "w--", linewidth=1.5,
                    label=f"trend slope={z[0]:.2f}")
        ax.set_xlabel("Ext Temp Mean C (synthetic)", color=MUTED)
        ax.set_ylabel("kWh / month", color=MUTED)
        ax.set_title("Scatter: Temp vs kWh per house", color=TEXT_COL, fontsize=9)
        if len(houses) <= 15:
            ax.legend(fontsize=6, facecolor=SURFACE, labelcolor=TEXT_COL,
                      loc="upper right")

        # Monthly dual axis
        ax2 = axes[1]
        mk  = dv.groupby("month")["kwh"].mean()
        mt  = dv.groupby("month")[tcol].mean()
        mos = sorted(mk.index.tolist())
        ax2t = ax2.twinx()
        ax2.plot(mos, [mk[m] for m in mos], color=col,
                 linewidth=2, marker="o", markersize=4, label="Mean kWh")
        ax2t.plot(mos, [mt[m] for m in mos], color="#f39c12",
                  linewidth=1.5, marker="s", markersize=4,
                  linestyle="--", label="Mean Temp C")
        ax2.set_xticks(range(1,13))
        ax2.set_xticklabels(MONTH_NAMES, fontsize=8, color=MUTED)
        ax2.set_ylabel("Mean kWh", color=col)
        ax2t.set_ylabel("Mean Temp C", color="#f39c12")
        ax2t.tick_params(colors="#f39c12")
        ax2.set_title("Monthly kWh vs Temperature", color=TEXT_COL, fontsize=9)
        ax2t.set_facecolor(SURFACE)
        for sp in ax2t.spines.values():
            sp.set_color(BORDER)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2t.get_legend_handles_labels()
        ax2.legend(l1+l2, lb1+lb2, fontsize=8,
                   facecolor=SURFACE, labelcolor=TEXT_COL)
        plt.tight_layout()
        html += f"<h3>{ap.replace('_',' ')}</h3>"
        html += fig_to_b64(fig)
        html += insight(
            "<strong>Note:</strong> Temperature values are synthetic — "
            "estimated from climate averages per country since original "
            "datasets do not include weather data. Correlation direction "
            "is meaningful; magnitude should be interpreted cautiously.")
    return html or "<p>No temperature data found.</p>"

# =============================================================================
#  SECTION 7 — HUMIDITY
# =============================================================================

def sec_humidity(ds_name, data, color):
    html = ""
    for ap, df in data.items():
        hcol = "ext_hum_mean"
        if hcol not in df.columns:
            continue
        dv = df[[hcol,"kwh","month","house_id"]].dropna()
        if len(dv) == 0:
            continue
        col = APPLIANCE_COLORS.get(ap, color)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        set_style(fig, axes)
        fig.suptitle(
            f"{ds_name} — {ap.replace('_',' ')} vs Humidity",
            color=TEXT_COL, fontsize=11, fontweight="bold")

        ax = axes[0]
        x, y = dv[hcol].values, dv["kwh"].values
        ax.scatter(x, y, alpha=0.35, s=15, color=col)
        if len(x) > 5:
            z  = np.polyfit(x, y, 1)
            xl = np.linspace(x.min(), x.max(), 100)
            ax.plot(xl, np.polyval(z, xl), "w--", linewidth=1.5,
                    label=f"slope={z[0]:.2f}")
            ax.legend(fontsize=8, facecolor=SURFACE, labelcolor=TEXT_COL)
        ax.set_xlabel("Ext Humidity Mean %", color=MUTED)
        ax.set_ylabel("kWh / month", color=MUTED)
        ax.set_title("Humidity vs Consumption", color=TEXT_COL, fontsize=9)

        ax2  = axes[1]
        mk   = dv.groupby("month")["kwh"].mean()
        mh   = dv.groupby("month")[hcol].mean()
        mos  = sorted(mk.index.tolist())
        ax2h = ax2.twinx()
        ax2.plot(mos, [mk[m] for m in mos], color=col,
                 linewidth=2, marker="o", markersize=4, label="Mean kWh")
        ax2h.plot(mos, [mh[m] for m in mos], color="#1abc9c",
                  linewidth=1.5, marker="s", markersize=4,
                  linestyle="--", label="Mean Humidity %")
        ax2.set_xticks(range(1,13))
        ax2.set_xticklabels(MONTH_NAMES, fontsize=8, color=MUTED)
        ax2.set_ylabel("Mean kWh", color=col)
        ax2h.set_ylabel("Mean Humidity %", color="#1abc9c")
        ax2h.tick_params(colors="#1abc9c")
        ax2.set_title("Monthly kWh vs Humidity", color=TEXT_COL, fontsize=9)
        ax2h.set_facecolor(SURFACE)
        for sp in ax2h.spines.values():
            sp.set_color(BORDER)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2h.get_legend_handles_labels()
        ax2.legend(l1+l2, lb1+lb2, fontsize=8,
                   facecolor=SURFACE, labelcolor=TEXT_COL)
        plt.tight_layout()
        html += f"<h3>{ap.replace('_',' ')}</h3>"
        html += fig_to_b64(fig)
    return html or "<p>No humidity data found.</p>"

# =============================================================================
#  SECTION 8 — VARIABILITY
# =============================================================================

def sec_variability(ds_name, data, color):
    apps  = list(data.keys())
    fig, axes = plt.subplots(1, len(apps),
                             figsize=(max(5, 4*len(apps)), 5),
                             squeeze=False)
    set_style(fig, axes.flat)
    fig.suptitle(f"{ds_name} — Within-House Variability (CV per House)",
                 color=TEXT_COL, fontsize=12, fontweight="bold")

    for idx, ap in enumerate(apps):
        ax  = axes[0][idx]
        col = APPLIANCE_COLORS.get(ap, color)
        rows = []
        for h, g in data[ap].groupby("house_id"):
            m = g["kwh"].mean()
            s = g["kwh"].std()
            cv = (s/m*100) if m > 0.1 else np.nan
            if not np.isnan(cv):
                rows.append({"h": h.split("_")[-1], "cv": cv})
        if not rows:
            ax.set_visible(False); continue
        rdf = pd.DataFrame(rows).sort_values("cv", ascending=False)
        bc  = ["#e74c3c" if v > 70 else "#f39c12" if v > 40 else col
               for v in rdf["cv"]]
        ax.barh(rdf["h"], rdf["cv"], color=bc, edgecolor=BORDER, height=0.6)
        ax.axvline(70, color="#e74c3c", linewidth=0.8, linestyle="--",
                   label="CV=70%")
        ax.axvline(40, color="#f39c12", linewidth=0.8, linestyle="--",
                   label="CV=40%")
        ax.set_xlabel("CV % (std/mean x 100)", color=MUTED)
        ax.set_title(ap.replace("_"," "), color=TEXT_COL, fontsize=9,
                     fontweight="bold")
        ax.legend(fontsize=7, facecolor=SURFACE, labelcolor=TEXT_COL)
        for bar, val in zip(ax.patches, rdf["cv"]):
            ax.text(val+0.5, bar.get_y()+bar.get_height()/2,
                    f"{val:.0f}%", va="center", fontsize=7, color=MUTED)
    plt.tight_layout()
    return fig_to_b64(fig)

# =============================================================================
#  SECTION 9 — ZERO MONTHS
# =============================================================================

def sec_zero_months(ds_name, data, color):
    apps  = list(data.keys())
    fig, axes = plt.subplots(1, len(apps),
                             figsize=(max(5, 4*len(apps)), 5),
                             squeeze=False)
    set_style(fig, axes.flat)
    fig.suptitle(f"{ds_name} — Zero-Consumption Months per House",
                 color=TEXT_COL, fontsize=12, fontweight="bold")

    for idx, ap in enumerate(apps):
        ax   = axes[0][idx]
        col  = APPLIANCE_COLORS.get(ap, color)
        df   = data[ap]
        zp   = (df.groupby("house_id")
                  .apply(lambda g: (g["kwh"]==0).mean()*100)
                  .sort_values(ascending=False))
        lbls = [h.split("_")[-1] for h in zp.index]
        bc   = ["#e74c3c" if v>30 else "#f39c12" if v>10 else col
                for v in zp.values]
        ax.barh(lbls, zp.values, color=bc, edgecolor=BORDER, height=0.6)
        ax.set_xlabel("% months = 0 kWh", color=MUTED)
        ax.set_title(ap.replace("_"," "), color=TEXT_COL, fontsize=9,
                     fontweight="bold")
        mx = max(zp.values) if len(zp) > 0 else 1
        ax.set_xlim(0, mx*1.3+2)
        for bar, val in zip(ax.patches, zp.values):
            ax.text(val+0.3, bar.get_y()+bar.get_height()/2,
                    f"{val:.1f}%", va="center", fontsize=7, color=MUTED)
    plt.tight_layout()
    return fig_to_b64(fig)

# =============================================================================
#  SECTION 10 — OUTLIERS
# =============================================================================

def sec_outliers(ds_name, data, color):
    html = ""

    if ds_name == "REFIT" and "FRIDGE" in data:
        df   = data["FRIDGE"]
        rows = []
        for h in sorted(df["house_id"].unique()):
            g    = df[df["house_id"]==h]
            iout = h in REFIT_OUTLIER_HOUSES
            rows.append({
                "House":     h,
                "Months":    len(g),
                "Mean kWh":  round(g["kwh"].mean(),2),
                "Std kWh":   round(g["kwh"].std(),2),
                "Max kWh":   round(g["kwh"].max(),2),
                "Status":    "OUTLIER - excluded from eval" if iout
                             else "Included",
                "Reason":    "Multi-appliance / outside training dist."
                             if iout else "--",
            })
        html += "<h3>FRIDGE — House Status (all 15 houses)</h3>"
        html += df_to_html(pd.DataFrame(rows))
        html += insight(
            f"<strong>Outlier houses:</strong> "
            f"{', '.join(sorted(REFIT_OUTLIER_HOUSES))}<br>"
            f"{REFIT_OUTLIER_REASON}", "excluded")

    if ds_name == "ENERTALK":
        html += insight(
            "<strong>Dataset excluded from all model training:</strong><br>"
            + DATASETS["ENERTALK"]["excluded_reason"], "excluded")

    # Auto-flag extreme houses across all datasets
    flagged_any = False
    for ap, df in data.items():
        flagged = []
        for h, g in df.groupby("house_id"):
            m  = g["kwh"].mean()
            s  = g["kwh"].std()
            cv = (s/m*100) if m > 0.1 else 0
            mx = g["kwh"].max()
            flags = []
            if cv > 100:
                flags.append(f"Very high CV ({cv:.0f}%) — erratic")
            if mx > m*5 and mx > 50:
                flags.append(f"Extreme spike {mx:.1f} kWh")
            if m < 0.5 and len(g) > 3:
                flags.append(f"Near-zero mean ({m:.2f} kWh)")
            if flags:
                flagged.append({"House": h, "Mean kWh": round(m,2),
                                "CV%": round(cv,1), "Max kWh": round(mx,1),
                                "Flags": "; ".join(flags)})
        if flagged:
            flagged_any = True
            html += f"<h3>{ap.replace('_',' ')} — Flagged Houses</h3>"
            html += df_to_html(pd.DataFrame(flagged))

    if not flagged_any and ds_name not in ("REFIT","ENERTALK"):
        html += insight("No statistically extreme houses identified.")
    return html

# =============================================================================
#  SECTION 11 — CROSS-APPLIANCE CORRELATION
# =============================================================================

def sec_cross_appliance(ds_name, data):
    if len(data) < 2:
        return "<p>Only one appliance available — no cross-appliance correlation.</p>"

    merged = None
    for ap, df in data.items():
        sub = df[["house_id","year_month","kwh"]].rename(columns={"kwh": ap})
        merged = sub if merged is None else \
                 merged.merge(sub, on=["house_id","year_month"], how="inner")

    if merged is None or len(merged) < 5:
        return "<p>Not enough overlapping house-month pairs for correlation.</p>"

    app_cols = [c for c in merged.columns
                if c not in ("house_id","year_month")]
    if len(app_cols) < 2:
        return "<p>Insufficient columns.</p>"

    corr = merged[app_cols].corr()
    n    = len(app_cols)
    cmap = LinearSegmentedColormap.from_list(
        "corr", ["#e74c3c", SURFACE, "#3498db"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    set_style(fig, axes)
    fig.suptitle(f"{ds_name} — Cross-Appliance Correlation",
                 color=TEXT_COL, fontsize=12, fontweight="bold")

    ax = axes[0]
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(colors=MUTED)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    lbs = [a.replace("_","\n") for a in app_cols]
    ax.set_xticklabels(lbs, fontsize=8, color=MUTED)
    ax.set_yticklabels(lbs, fontsize=8, color=MUTED)
    ax.set_title("Pearson Correlation Matrix", color=TEXT_COL, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center",
                    va="center", fontsize=9,
                    color="white" if abs(corr.values[i,j]) > 0.5 else MUTED)

    ax2 = axes[1]
    a1, a2 = app_cols[0], app_cols[1]
    ax2.scatter(merged[a1], merged[a2], alpha=0.4, s=15,
                color=APPLIANCE_COLORS.get(a1,"#3498db"))
    ax2.set_xlabel(a1.replace("_"," ")+" kWh", color=MUTED)
    ax2.set_ylabel(a2.replace("_"," ")+" kWh", color=MUTED)
    r, p = stats.pearsonr(merged[a1].fillna(0), merged[a2].fillna(0))
    pstr = "<0.001" if p < 0.001 else f"{p:.3f}"
    ax2.set_title(f"r={r:.3f}  p={pstr}", color=TEXT_COL, fontsize=9)
    plt.tight_layout()
    return fig_to_b64(fig)

# =============================================================================
#  SECTION 12 — FULL STATS TABLE
# =============================================================================

def sec_stats_table(ds_name, data):
    rows = []
    for ap, df in data.items():
        for h, g in df.groupby("house_id"):
            m  = g["kwh"].mean()
            s  = g["kwh"].std()
            cv = (s/m*100) if m > 0.1 else np.nan
            q1, med, q3 = np.percentile(g["kwh"], [25, 50, 75])
            rows.append({
                "Appliance":  ap.replace("_"," "),
                "House":      h,
                "Months":     len(g),
                "Mean kWh":   round(m, 2),
                "Median kWh": round(med, 2),
                "Std kWh":    round(s, 2),
                "CV%":        round(cv, 1) if not np.isnan(cv) else "--",
                "Q1":         round(q1, 2),
                "Q3":         round(q3, 2),
                "Max kWh":    round(g["kwh"].max(), 2),
                "Zero Mo%":   round((g["kwh"]==0).mean()*100, 1),
                "Skewness":   round(float(stats.skew(g["kwh"].dropna())), 2),
            })
    return df_to_html(pd.DataFrame(rows))

# =============================================================================
#  HTML BUILDER
# =============================================================================

def build_html(ds_name, country, color, sections):
    toc  = "".join(
        f'<a href="#sec{i}">{title}</a>'
        for i, (title, _) in enumerate(sections))
    body = "".join(
        f'<section id="sec{i}"><h2>{title}</h2>{content}</section><hr>'
        for i, (title, content) in enumerate(sections))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>{ds_name} Analysis</title>
<style>
:root{{--bg:#0f1117;--sf:#1a1d27;--bd:#2a2d3a;--tx:#e2e8f0;
      --mu:#94a3b8;--ac:{color};--font:'Segoe UI',system-ui,sans-serif;
      --mono:'Cascadia Code','Fira Code',monospace}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--tx);font-family:var(--font);
      font-size:14px;line-height:1.65}}
header{{background:linear-gradient(135deg,{color}22 0%,#0f1117 100%);
        padding:36px 52px 24px;border-bottom:2px solid var(--ac)}}
header h1{{font-size:24px;font-weight:700;color:#fff}}
header p{{color:var(--mu);margin-top:5px;font-size:12px}}
nav{{background:var(--sf);border-bottom:1px solid var(--bd);
     padding:9px 52px;display:flex;gap:16px;flex-wrap:wrap}}
nav a{{color:var(--ac);text-decoration:none;font-size:11.5px;
       font-weight:500;opacity:.8}}
nav a:hover{{opacity:1;text-decoration:underline}}
main{{max-width:1200px;margin:0 auto;padding:32px 44px 68px}}
section{{margin-bottom:48px}}
h2{{font-size:16px;font-weight:700;color:#fff;
    border-left:3px solid var(--ac);padding-left:9px;margin-bottom:16px}}
h3{{font-size:11.5px;font-weight:600;color:var(--mu);
    text-transform:uppercase;letter-spacing:.5px;margin:18px 0 7px}}
hr{{border:none;border-top:1px solid var(--bd);margin:4px 0 32px}}
.data-table{{width:100%;border-collapse:collapse;
             font-size:11px;font-family:var(--mono)}}
.data-table th{{background:var(--sf);color:var(--ac);
                padding:6px 10px;text-align:left;
                border-bottom:1px solid var(--bd);
                font-weight:600;font-size:10px;
                text-transform:uppercase;letter-spacing:.4px}}
.data-table td{{padding:5px 10px;border-bottom:1px solid var(--bd)}}
.data-table tr:nth-child(even) td{{background:rgba(255,255,255,.02)}}
.data-table tr:hover td{{background:rgba(255,255,255,.05)}}
.insight{{background:var(--sf);border:1px solid var(--bd);
          border-left:3px solid var(--ac);border-radius:5px;
          padding:11px 15px;margin:12px 0;font-size:12.5px;
          color:var(--mu);line-height:1.7}}
.insight strong{{color:var(--tx)}}
.excluded{{border-left-color:#e74c3c}}
img{{display:block;margin:12px auto;max-width:100%;border-radius:6px}}
</style>
</head>
<body>
<header>
  <h1>Dataset Analysis: {ds_name} ({country})</h1>
  <p>Monthly household appliance energy consumption analysis for thesis</p>
</header>
<nav>{toc}</nav>
<main>{body}</main>
</body>
</html>"""

# =============================================================================
#  MAIN
# =============================================================================

def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  COMPREHENSIVE DATA ANALYSIS — PER DATASET REPORTS")
    print(f"{'='*60}")

    for ds_name, ds_cfg in DATASETS.items():
        print(f"\n{'='*60}")
        print(f"  {ds_name} ({ds_cfg['country']})")
        print(f"{'='*60}")

        data = load_dataset(ds_name)
        if not data:
            print(f"  [SKIP] No data loaded.")
            continue

        color    = ds_cfg["color"]
        sections = []

        print("  [1/12] Overview");      sections.append(("1. Dataset Overview", sec_overview(ds_name, data, ds_cfg)))
        print("  [2/12] Distributions"); sections.append(("2. Consumption Distributions", sec_distribution(ds_name, data, color)))
        print("  [3/12] Time series");   sections.append(("3. Per-House Monthly Time Series", sec_timeseries(ds_name, data, color)))
        print("  [4/12] Seasonality");   sections.append(("4. Seasonal Patterns", sec_seasonality(ds_name, data, color)))
        print("  [5/12] Heatmap");       sections.append(("5. Consumption Heatmap (House x Month)", sec_heatmap(ds_name, data)))
        print("  [6/12] Temperature");   sections.append(("6. Temperature Analysis", sec_temperature(ds_name, data, color)))
        print("  [7/12] Humidity");      sections.append(("7. Humidity Analysis", sec_humidity(ds_name, data, color)))
        print("  [8/12] Variability");   sections.append(("8. Within-House Variability", sec_variability(ds_name, data, color)))
        print("  [9/12] Zero months");   sections.append(("9. Zero-Consumption Months", sec_zero_months(ds_name, data, color)))
        print("  [10/12] Outliers");     sections.append(("10. Outlier & Dropped House Documentation", sec_outliers(ds_name, data, color)))
        print("  [11/12] Cross-appl.");  sections.append(("11. Cross-Appliance Correlation", sec_cross_appliance(ds_name, data)))
        print("  [12/12] Stats table");  sections.append(("12. Full Statistical Summary per House", sec_stats_table(ds_name, data)))

        html     = build_html(ds_name, ds_cfg["country"], color, sections)
        out_path = OUTPUT_DIR / f"{ds_name.lower()}_analysis.html"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"  [SAVED] {out_path.name}")

    print(f"\n{'='*60}")
    print(f"  ALL REPORTS COMPLETE")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run()
