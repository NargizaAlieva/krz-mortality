"""
Task 2 - Step 3: error analysis tables and figures.
Reads data/clean/predictions_rolling_2018_2022.csv and tables/T2_*.csv (from 05_models.py).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN, TABLES, FIG = (os.path.join(ROOT, d) for d in ("data/clean", "tables", "figures"))
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.family": "DejaVu Sans",
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False})
MODELS = ["persistence", "drift", "linear", "random_forest", "xgboost"]
BOOSTER = pd.read_csv(os.path.join(TABLES, "T2_01_metrics.csv"))["booster_impl"].iloc[0]
LABEL = {"persistence": "Persistence", "drift": "Drift (trend)", "linear": "Linear regression",
         "random_forest": "Random forest",
         "xgboost": "XGBoost" if BOOSTER == "xgboost" else "Gradient boosting (XGBoost stand-in)"}
COL = {"persistence": INK2, "drift": "#9e9d98", "linear": C[3], "random_forest": C[2], "xgboost": C[6]}
TNAME = {"ihd": "Ischaemic heart disease", "allc": "All causes", "cvd": "Stroke (cerebrovascular)"}
SRC = "Source: WHO HFA-MDB / HFA-DB; expanding-window forecasts, test years 2018-2022."

res = pd.read_csv(os.path.join(CLEAN, "predictions_rolling_2018_2022.csv"))
met = pd.read_csv(os.path.join(TABLES, "T2_01_metrics.csv"))
sig = pd.read_csv(os.path.join(TABLES, "T2_02_significance_vs_persistence.csv"))
panel = pd.read_csv(os.path.join(CLEAN, "panel_country_sex_year.csv"))
full = res[res.features == "full"]
PRE = "all countries, pre-COVID test years 2018-2019"


def finish(fig, name, src=SRC):
    fig.text(0.01, 0.005, src, fontsize=7, color=INK2)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Tables: reliability summary (rank of each model per target x horizon, pre-COVID MAE)
# ---------------------------------------------------------------------------------------------
pre = met[(met.subset == PRE) & (met.features == "full")].copy()
pre["rank_MAE"] = pre.groupby(["target", "horizon"])["MAE"].rank()
pre["rank_RMSE"] = pre.groupby(["target", "horizon"])["RMSE"].rank()
rel = pre.groupby("model").agg(mean_rank_MAE=("rank_MAE", "mean"), mean_rank_RMSE=("rank_RMSE", "mean"),
                               worst_skill_pct=("skill_vs_persistence_pct", "min"),
                               best_skill_pct=("skill_vs_persistence_pct", "max"),
                               mean_abs_bias=("bias", lambda b: b.abs().mean())).sort_values("mean_rank_MAE")
rel.round(2).to_csv(os.path.join(TABLES, "T2_07_model_reliability_summary.csv"))
ab = met[met.subset == PRE].pivot_table(index=["target", "horizon", "model"], columns="features", values="MAE")
ab["pct_change_full_vs_lags"] = 100 * (ab["full"] / ab["lags"] - 1)
ab.round(2).to_csv(os.path.join(TABLES, "T2_08_predictor_ablation_full_vs_lags.csv"))

# ---------------------------------------------------------------------------------------------
# F12 Kyrgyzstan: actual vs predicted (IHD, both sexes), h = 1 and h = 3
# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
act = panel[(panel.country == "KGZ") & (panel.sex == "both")].set_index("year")["ihd"]
for ax, h in zip(axes, (1, 3)):
    ax.plot(act.loc[2008:].index, act.loc[2008:].values, color=INK, lw=2.4, marker="o", ms=3, label="Actual")
    k = full[(full.country == "KGZ") & (full.sex == "both") & (full.target == "ihd") & (full.horizon == h)]
    for j, m in enumerate(MODELS):
        ax.plot(k.target_year + (j - 2) * 0.07, k[m], color=COL[m], lw=0, marker="o", ms=5,
                markeredgecolor=SURF, markeredgewidth=0.6)
    ax.axvspan(2019.5, 2021.5, color=GRID, alpha=0.6, lw=0)
    ax.axvline(2017.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(2017.6, 470, "test years →", fontsize=7.5, color=INK2)
    ax.set_title(f"{h}-year-ahead forecasts", fontsize=9.5)
    ax.set_xticks(range(2008, 2023, 2))
axes[0].set_ylabel("IHD deaths per 100 000 (age-std.)")
fig.legend(handles=[Line2D([], [], color=INK, lw=2.4, marker="o", ms=3, label="Actual")] +
           [Line2D([], [], color=COL[m], lw=0, marker="o", ms=6, label=LABEL[m]) for m in MODELS],
           loc="upper center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, 1.04))
fig.suptitle("Kyrgyzstan, ischaemic heart disease: actual vs predicted", y=1.1, fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 1))
finish(fig, "F12_kgz_ihd_actual_vs_predicted")

# ---------------------------------------------------------------------------------------------
# F13 skill vs persistence with 95% cluster-bootstrap CI (pre-COVID), forest plot
# ---------------------------------------------------------------------------------------------
s = sig[sig.subset == PRE].copy()
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharex=False)
for ax, t in zip(axes, ["ihd", "allc", "cvd"]):
    q = s[s.target == t]
    ylab, y = [], 0
    for h in (1, 3):
        for m in ["drift", "linear", "random_forest", "xgboost"]:
            r = q[(q.horizon == h) & (q.model == m)].iloc[0]
            col = COL[m]
            ax.hlines(y, r.ci95_lo, r.ci95_hi, color=col, lw=3, alpha=0.45)
            ax.plot(r.mae_minus_persistence, y, "o", color=col, ms=6, markeredgecolor=SURF)
            ylab.append(f"h={h}  {LABEL[m].replace(' (XGBoost stand-in)', '*')}")
            y += 1
        y += 0.6
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks([i if i < 4 else i + 0.6 for i in range(8)])
    ax.set_yticklabels(ylab, fontsize=7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(TNAME[t], fontsize=9.5)
    ax.set_xlabel("MAE minus persistence MAE\n(per 100 000; < 0 = better)", fontsize=7.5)
fig.suptitle("Gain over the naive forecast, pre-COVID test years 2018-2019 (95% CI, country bootstrap)",
             y=1.03, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
finish(fig, "F13_gain_vs_persistence_ci", SRC + ("" if BOOSTER == "xgboost" else
       "  * gradient boosting run with sklearn HistGradientBoosting in place of XGBoost."))

# ---------------------------------------------------------------------------------------------
# F14 MAE by test year (IHD): COVID shock
# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, h in zip(axes, (1, 3)):
    q = full[(full.target == "ihd") & (full.horizon == h)]
    w = 0.16
    for j, m in enumerate(MODELS):
        v = q.assign(e=(q[m] - q.y_next).abs()).groupby("target_year")["e"].mean()
        ax.bar(v.index + (j - 2) * w, v.values, width=w - 0.02, color=COL[m], label=LABEL[m])
    ax.set_title(f"{h}-year-ahead", fontsize=9.5)
    ax.set_xticks(range(2018, 2023))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("MAE, IHD deaths per 100 000")
axes[0].legend(fontsize=7.5, loc="upper left")
fig.suptitle("Forecast error by test year, all countries (IHD)", y=1.02, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
finish(fig, "F14_mae_by_year_ihd")

# ---------------------------------------------------------------------------------------------
# F15 predicted vs actual scatter (IHD, h = 3, pre-COVID) persistence vs random forest
# ---------------------------------------------------------------------------------------------
q = full[(full.target == "ihd") & (full.horizon == 3) & (full.target_year <= 2019)]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4), sharex=True, sharey=True)
for ax, m in zip(axes, ["persistence", "random_forest"]):
    e = (q[m] - q.y_next).abs().mean()
    ax.scatter(q.y_next, q[m], s=12, color=COL[m], alpha=0.7, lw=0)
    kg = q[q.country == "KGZ"]
    ax.scatter(kg.y_next, kg[m], s=40, facecolor="none", edgecolor=C[7], lw=1.4, label="Kyrgyzstan")
    lim = [20, max(q.y_next.max(), q[m].max()) * 1.05]
    ax.plot(lim, lim, color=INK, lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.FixedLocator([20, 50, 100, 200, 500]))
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(plt.NullFormatter())
    ax.set_title(f"{LABEL[m]}  (MAE {e:.1f})", fontsize=9.5)
    ax.set_xlabel("Actual SDR")
axes[0].set_ylabel("Predicted SDR")
axes[1].legend(fontsize=7.5, loc="upper left")
fig.suptitle("IHD, 3-year-ahead, test years 2018-2019 (log scales)", y=1.02, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
finish(fig, "F15_pred_vs_actual_scatter")

# ---------------------------------------------------------------------------------------------
# F16 largest country errors (IHD, h=3, pre-COVID) - error analysis
# ---------------------------------------------------------------------------------------------
c = (q.assign(rf=(q.random_forest - q.y_next).abs(), pe=(q.persistence - q.y_next).abs())
      .groupby("country_name")[["rf", "pe"]].mean().sort_values("rf", ascending=False).head(12))
fig, ax = plt.subplots(figsize=(7, 4))
y = np.arange(len(c))
ax.barh(y - 0.18, c.rf, height=0.34, color=COL["random_forest"], label=LABEL["random_forest"])
ax.barh(y + 0.18, c.pe, height=0.34, color="#b9b8b2", label="Persistence")
ax.set_yticks(y)
ax.set_yticklabels(c.index, fontsize=8)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel("MAE, IHD deaths per 100 000")
ax.set_title("Where 3-year IHD forecasts fail most (test years 2018-2019)")
ax.legend(fontsize=8, loc="lower right")
fig.subplots_adjust(bottom=0.16)
finish(fig, "F16_errors_by_country")


# ---------------------------------------------------------------------------------------------
# F17 Kyrgyzstan: actual vs predicted for all three targets, both horizons (both sexes)
# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True)
for i, t in enumerate(["ihd", "cvd", "allc"]):
    act = panel[(panel.country == "KGZ") & (panel.sex == "both")].set_index("year")[t]
    for j, h in enumerate((1, 3)):
        ax = axes[i, j]
        ax.plot(act.loc[2010:].index, act.loc[2010:].values, color=INK, lw=2.2, marker="o", ms=3)
        k = full[(full.country == "KGZ") & (full.sex == "both") & (full.target == t) & (full.horizon == h)]
        for jj, m in enumerate(MODELS):
            ax.plot(k.target_year + (jj - 2) * 0.07, k[m], color=COL[m], lw=0, marker="o", ms=4.5,
                    markeredgecolor=SURF, markeredgewidth=0.5)
        ax.axvspan(2019.5, 2021.5, color=GRID, alpha=0.6, lw=0)
        ax.axvline(2017.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.set_title(f"{TNAME[t]}, {h}-year-ahead", fontsize=9)
        ax.set_xticks(range(2010, 2023, 2))
    axes[i, 0].set_ylabel("SDR per 100 000")
fig.legend(handles=[Line2D([], [], color=INK, lw=2.2, marker="o", ms=3, label="Actual")] +
           [Line2D([], [], color=COL[m], lw=0, marker="o", ms=6, label=LABEL[m]) for m in MODELS],
           loc="upper center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Kyrgyzstan, both sexes: actual vs predicted, test years 2018-2022", y=1.05, fontweight="bold")
fig.tight_layout(rect=(0, 0.02, 1, 1))
finish(fig, "F17_kgz_all_targets_actual_vs_predicted")

# ---------------------------------------------------------------------------------------------
# F18 panel-wide predicted vs actual, all targets, 3-year-ahead, random forest, all test years
# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
for ax, t in zip(axes, ["ihd", "cvd", "allc"]):
    q = full[(full.target == t) & (full.horizon == 3)]
    for pre_c, lab_, col in [(True, "2018-2019", COL["random_forest"]), (False, "2020-2022 (COVID)", C[7])]:
        qq = q[(q.target_year <= 2019) == pre_c]
        ax.scatter(qq.y_next, qq.random_forest, s=9, alpha=0.6, color=col, lw=0, label=lab_)
    lo, hi = q[["y_next", "random_forest"]].min().min() * 0.9, q[["y_next", "random_forest"]].max().max() * 1.1
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.FixedLocator([10, 20, 50, 100, 200, 500, 1000, 2000]))
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(TNAME[t], fontsize=9.5)
    ax.set_xlabel("Actual SDR")
axes[0].set_ylabel("Predicted SDR (random forest)")
axes[0].legend(fontsize=7.5, loc="upper left")
fig.suptitle("All countries, 3-year-ahead random forest forecasts vs actual (log scales)", y=1.03, fontweight="bold")
fig.tight_layout(rect=(0, 0.05, 1, 1))
finish(fig, "F18_pred_vs_actual_all_targets")

# ---------------------------------------------------------------------------------------------
# T2_12 Central Asia: forecast errors per country (only countries with registered SDRs in the test
# years enter the panel: Kyrgyzstan, Kazakhstan, Uzbekistan up to 2019; Tajikistan and Turkmenistan
# have no target values in 2015-2022, see Task 1 table T08b)
# ---------------------------------------------------------------------------------------------
CA = {"KGZ": "Kyrgyzstan", "KAZ": "Kazakhstan", "UZB": "Uzbekistan", "TJK": "Tajikistan", "TKM": "Turkmenistan"}
ca_rows = []
for (t, h), q in full[full.country.isin(CA)].groupby(["target", "horizon"]):
    for period, qq in [("2018-2019", q[q.target_year <= 2019]), ("2018-2022", q)]:
        for cty, qc in qq.groupby("country"):
            r = {"target": t, "horizon": h, "period": period, "country": CA[cty], "n": len(qc)}
            for m in MODELS:
                r[f"MAE_{m}"] = (qc[m] - qc.y_next).abs().mean()
            r["best_model"] = min(MODELS, key=lambda m: r[f"MAE_{m}"])
            ca_rows.append(r)
pd.DataFrame(ca_rows).round(2).to_csv(os.path.join(TABLES, "T2_12_central_asia_errors.csv"), index=False)

print("Task 2 figures and tables written; booster:", BOOSTER)
print(rel.round(2).to_string())
