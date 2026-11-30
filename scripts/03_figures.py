"""
Task 1 - Step 3: figures (PNG 300 dpi + PDF for the paper).
Reads data/clean and tables/, writes figures/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN, TABLES, FIG = (os.path.join(ROOT, d) for d in ("data/clean", "tables", "figures"))
os.makedirs(FIG, exist_ok=True)

# palette (validated reference categorical order) and ink
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEX = {"both": "#52514e", "male": C[0], "female": C[1]}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
})

mdb = pd.read_csv(os.path.join(CLEAN, "mdb_kgz_long.csv"))
ca = pd.read_csv(os.path.join(CLEAN, "mdb_ca_panel.csv"))
lead = pd.read_csv(os.path.join(TABLES, "T01_leading_causes_2022.csv"))
TOP5 = lead.head(5)[["cause", "cause_short"]].values.tolist()
SOURCE = "Source: WHO Regional Office for Europe, European Mortality Database (HFA-MDB); registered deaths."


def series(metric, cause, sex="both", age="TOTAL", df=None):
    df = mdb if df is None else df
    q = df[(df.metric == metric) & (df.cause == cause) & (df.sex == sex) & (df.age_group == age)]
    return q.set_index("year")["value"].sort_index()


def finish(fig, name, source=SOURCE):
    fig.text(0.01, 0.005, source, fontsize=7, color=INK2, ha="left", va="bottom")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def spread(values, gap):
    """Return label positions (same order as input) nudged apart by at least `gap`."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def mark_periods(ax, covid=True):
    ax.axvline(1999.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(1999.7, ax.get_ylim()[1], " ICD-9 | ICD-10", fontsize=7, color=INK2, va="top")
    if covid:
        ax.axvspan(2019.5, 2021.5, color="#e4e3df", alpha=0.6, lw=0)
        ax.text(2020.5, ax.get_ylim()[1], "COVID", fontsize=7, color=INK2, va="top", ha="center")


# F1 all-cause age-standardised mortality by sex, 1981-2022 ---------------------------------
fig, ax = plt.subplots(figsize=(7, 3.6))
for sex, lab in [("male", "Male"), ("female", "Female"), ("both", "Both sexes")]:
    y = series("sdr", "All causes", sex).loc[:2022]
    yf = y.reindex(range(y.index.min(), 2023))     # leave the 1983-84 gap visible
    ax.plot(yf.index, yf.values, color=SEX[sex], lw=2 if sex != "both" else 1.6,
            ls="-" if sex != "both" else (0, (4, 2)), marker="o", ms=0)
    ax.text(y.index[-1] + 0.4, y.values[-1], f"{lab} {y.values[-1]:.0f}", color=INK, fontsize=8, va="center")
ax.set_xlim(1980, 2026.5)
ax.set_ylim(0, None)
ax.set_ylabel("Deaths per 100 000 (age-standardised)")
ax.set_title("All-cause mortality, Kyrgyzstan, 1981-2022")
mark_periods(ax)
ax.legend(handles=[Line2D([], [], color=SEX[s], ls=l, lw=2, label=t) for s, l, t in
                   [("male", "-", "Male"), ("female", "-", "Female"), ("both", (0, (4, 2)), "Both sexes")]],
          loc="lower left", ncol=3, fontsize=8)
ax.text(1982.2, 1680, "1983-84:\nno data", fontsize=7, color=INK2)
finish(fig, "F01_all_cause_sdr_by_sex")

# F2 leading causes 2022 (registered deaths) ------------------------------------------------
res = pd.read_csv(os.path.join(TABLES, "T01b_residual_groups_2022.csv"))
fig, ax = plt.subplots(figsize=(7, 4.2))
names = lead.cause_short.tolist()[::-1]
vals = lead.deaths.tolist()[::-1]
cols = [C[0] if n in [t[1] for t in TOP5] else "#86b6ef" for n in names]
ax.barh(names, vals, color=cols, height=0.7)
for i, (v, p) in enumerate(zip(vals, lead.pct_of_all_deaths.tolist()[::-1])):
    ax.text(v + 120, i, f"{v:,.0f}  ({p:.1f}%)", va="center", fontsize=8, color=INK)
ax.set_xlim(0, max(vals) * 1.25)
ax.set_xlabel("Registered deaths, 2022 (both sexes)")
ax.set_title("Ten leading specific causes of death, Kyrgyzstan, 2022")
ax.grid(axis="y", visible=False)
note = "Not ranked (broad or ill-defined groups): " + "; ".join(
    f"{r.cause_short} {r.deaths_2022:,.0f}" for r in res.sort_values("deaths_2022", ascending=False).itertuples())
fig.text(0.01, 0.035, note, fontsize=6.5, color=INK2, wrap=True)
fig.subplots_adjust(bottom=0.17)
finish(fig, "F02_leading_causes_2022")

# F3 top-5 trends indexed (2000 = 100) ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
ends = []
for i, (cause, short) in enumerate(TOP5):
    y = series("sdr", cause).loc[2000:2022]
    idx = 100 * y / y.loc[2000]
    ax.plot(idx.index, idx.values, color=C[i])
    ends.append([idx.values[-1], short, C[i], y.values[-1]])
ends.sort()
lab_y = []
for v, short, col, raw in ends:      # simple label de-collision
    yy = v if not lab_y or v - lab_y[-1] > 7 else lab_y[-1] + 7
    lab_y.append(yy)
    ax.text(2022.5, yy, f"{short} ({raw:.0f})", fontsize=7.5, color=INK, va="center")
    ax.plot([2022, 2022.4], [v, yy], color=col, lw=0.8)
ax.axhline(100, color=INK2, lw=0.8)
ax.set_xlim(1999.5, 2032)
ax.set_xticks(range(2000, 2023, 5))
ax.set_ylabel("Age-standardised rate, index (2000 = 100)")
ax.set_title("Change in the five leading causes, 2000-2022 (both sexes)")
ax.axvspan(2019.5, 2021.5, color="#e4e3df", alpha=0.6, lw=0)
ax.text(2020.5, ax.get_ylim()[1], "COVID", fontsize=7, color=INK2, va="top", ha="center")
ax.legend(handles=[Line2D([], [], color=C[i], lw=2, label=s) for i, (_, s) in enumerate(TOP5)],
          loc="lower left", fontsize=7.5)
fig.text(0.01, 0.04, "Labels show the 2022 rate per 100 000.", fontsize=7, color=INK2)
fig.subplots_adjust(bottom=0.15)
finish(fig, "F03_top5_trends_indexed")

# F4 top-5 small multiples, rates by sex ------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(9, 5.4))
for ax, (cause, short) in zip(axes.flat, [["All causes", "All causes"]] + TOP5):
    for sex in ("male", "female", "both"):
        y = series("sdr", cause, sex).loc[2000:2022]
        ax.plot(y.index, y.values, color=SEX[sex], lw=1.8 if sex != "both" else 1.2,
                ls="-" if sex != "both" else (0, (4, 2)))
    ax.set_title(short, fontsize=9)
    ax.set_ylim(0, None)
    ax.set_xticks([2000, 2010, 2020])
    ax.axvspan(2019.5, 2021.5, color="#e4e3df", alpha=0.6, lw=0)
axes[0, 0].set_ylabel("per 100 000 (age-std.)")
axes[1, 0].set_ylabel("per 100 000 (age-std.)")
fig.legend(handles=[Line2D([], [], color=SEX[s], ls=l, lw=2, label=t) for s, l, t in
                    [("male", "-", "Male"), ("female", "-", "Female"), ("both", (0, (4, 2)), "Both sexes")]],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
fig.suptitle("Leading causes by sex, 2000-2022 (each panel has its own scale)", y=1.04, fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 1))
finish(fig, "F04_top5_by_sex_small_multiples")

# F5 male-to-female rate ratio -----------------------------------------------------------------
sx = pd.read_csv(os.path.join(TABLES, "T05_sex_comparison.csv"))
order = ["All causes"] + [s for _, s in TOP5]
fig, ax = plt.subplots(figsize=(7, 3.6))
w = 0.38
for j, (yr, col) in enumerate([(2000, "#86b6ef"), (2022, C[0])]):
    v = sx[sx.year == yr].set_index("cause").loc[order, "rate_ratio_m_f"]
    xs = np.arange(len(order)) + (j - 0.5) * w
    ax.bar(xs, v.values, width=w - 0.03, color=col, label=str(yr))
    for x, val in zip(xs, v.values):
        ax.text(x, val + 0.03, f"{val:.2f}", ha="center", fontsize=7, color=INK)
ax.axhline(1, color=INK2, lw=0.8)
ax.set_xticks(range(len(order)))
SHORT = {"Ischaemic heart disease": "Ischaemic\nheart disease", "Stroke (cerebrovascular)": "Stroke",
         "Chronic liver disease & cirrhosis": "Liver disease\n& cirrhosis", "Chronic lower respiratory diseases": "Chronic lower\nresp. diseases"}
ax.set_xticklabels([SHORT.get(o, o) for o in order], fontsize=7.5)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Male / female rate ratio")
ax.set_title("Male excess mortality (age-standardised), 2000 vs 2022")
ax.legend(loc="upper left", fontsize=8)
fig.subplots_adjust(bottom=0.2)
finish(fig, "F05_sex_rate_ratio")

# F6 age profile ---------------------------------------------------------------------------------
ag = pd.read_csv(os.path.join(TABLES, "T06_age_comparison.csv"))
bands = ["0-14", "15-29", "30-44", "45-59", "60-74", "75+"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
a = ag[ag.cause == "All causes"].set_index(["age_band", "sex"])
ax = axes[0]
for j, (sex, lab) in enumerate([("male", "Male"), ("female", "Female")]):
    v = [a.loc[(b, sex), "sdr_2022"] for b in bands]
    xs = np.arange(len(bands)) + (j - 0.5) * 0.38
    ax.bar(xs, v, width=0.35, color=SEX[sex], label=lab)
ax.set_yscale("log")
ax.set_xticks(range(len(bands)))
ax.set_xticklabels(bands)
ax.set_xlabel("Age group")
ax.set_ylabel("Deaths per 100 000 (log scale)")
ax.set_title("All-cause mortality by age and sex, 2022", fontsize=9.5)
ax.grid(axis="x", visible=False)
ax.legend(fontsize=8)
ax = axes[1]
rr = [a.loc[(b, "male"), "sdr_2022"] / a.loc[(b, "female"), "sdr_2022"] for b in bands]
ax.bar(range(len(bands)), rr, color=C[0], width=0.6)
for i, v in enumerate(rr):
    ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=8, color=INK)
ax.axhline(1, color=INK2, lw=0.8)
ax.set_xticks(range(len(bands)))
ax.set_xticklabels(bands)
ax.set_xlabel("Age group")
ax.set_ylabel("Male / female rate ratio")
ax.set_title("Male excess is largest at working ages", fontsize=9.5)
ax.grid(axis="x", visible=False)
fig.tight_layout()
finish(fig, "F06_age_profile")

# F7 heatmap: % change 2000-2022 by age and cause (diverging) -----------------------------------
piv = ag[ag.sex == "both"].pivot_table(index="cause", columns="age_band", values="pct_change_2000_2022")[bands]
piv = piv.loc[order]
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
div = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#efeeea", "#f4a37f", "#c2410c"])
fig, ax = plt.subplots(figsize=(7, 3.4))
lim = 100
im = ax.imshow(piv.values.clip(-lim, lim), cmap=div, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
base = ag[ag.sex == "both"].pivot_table(index="cause", columns="age_band", values="sdr_2000")[bands].loc[order]
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v, b0 = piv.values[i, j], base.values[i, j]
        if np.isnan(v) or b0 < 2:      # unstable: fewer than 2 deaths per 100 000 at baseline
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#d6d5d0", lw=0))
            ax.text(j, i, "small\nnumbers", ha="center", va="center", fontsize=6.5, color=INK2)
            continue
        ax.text(j, i, f"{v:+.0f}%", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 60 else INK)
ax.set_xticks(range(len(bands)))
ax.set_xticklabels(bands)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=8)
ax.grid(False)
ax.set_title("Change in age-specific mortality, 2000 to 2022 (both sexes)")
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("% change (clipped at ±100%)", fontsize=7.5)
cb.outline.set_visible(False)
fig.text(0.01, 0.04, "Grey cells: baseline rate below 2 per 100 000 (change not interpretable).", fontsize=7, color=INK2)
fig.subplots_adjust(bottom=0.16)
finish(fig, "F07_age_cause_change_heatmap")

# F8 estimated (GHE) vs registered (MDB) deaths, 2023 ------------------------------------------
ev = pd.read_csv(os.path.join(TABLES, "T07_estimated_vs_registered_2023.csv"))
ev = ev[(ev.sex == "both") & ~ev.ghe_cause.isin(["All Causes", "COVID-19"])].copy()
ev = ev.sort_values("ratio_est_to_reg")
fig, ax = plt.subplots(figsize=(7, 4.2))
y = np.arange(len(ev))
ax.hlines(y, ev.ghe_low / ev.registered_2023, ev.ghe_high / ev.registered_2023, color="#86b6ef", lw=4)
ax.scatter(ev.ratio_est_to_reg, y, color=C[0], s=36, zorder=3, label="WHO estimate / registered (95% UI)")
ax.axvline(1, color=INK, lw=1)
ax.set_xscale("log")
ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 5])
ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3", "5"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_yticks(y)
ax.set_yticklabels([f"{g}  ({r:,.0f} reg.)" for g, r in zip(ev.ghe_cause, ev.registered_2023)], fontsize=7.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Ratio of WHO GHE estimated deaths to registered deaths (log scale)")
ax.set_title("Estimated vs registered deaths, Kyrgyzstan, 2023")
ax.text(1.03, len(ev) - 0.6, "estimate higher →", fontsize=7.5, color=INK2)
ax.text(0.97, len(ev) - 0.6, "← estimate lower", fontsize=7.5, color=INK2, ha="right")
ax.legend(loc="lower right", fontsize=7.5)
fig.subplots_adjust(bottom=0.16)
finish(fig, "F08_estimated_vs_registered_2023",
       "Sources: WHO Global Health Estimates 2023 (estimates, 95% uncertainty interval); WHO HFA-MDB (registered deaths, 2023).")

# F9 data quality: ill-defined and residual shares ---------------------------------------------
q = pd.read_csv(os.path.join(TABLES, "Q02_ill_defined_and_residual_shares.csv"))
fig, ax = plt.subplots(figsize=(7, 3.4))
labs = {"pct_ill_defined": "Ill-defined (R00-R99)", "pct_other_heart_residual": "Other heart diseases (residual)",
        "pct_sudden_unknown": "Sudden death, cause unknown", "pct_undetermined_intent": "Undetermined intent"}
lasts = []
for i, (col, lab) in enumerate(labs.items()):
    ax.plot(q.year, q[col], color=C[i], marker="o", ms=0)
    last = q.dropna(subset=[col]).iloc[-1]
    lasts.append((last.year, last[col], lab))
for (yr, v, lab), pos in zip(lasts, spread([l[1] for l in lasts], 0.45)):
    ax.text(yr + 0.5, pos, lab, fontsize=7.5, color=INK, va="center")
ax.set_xlim(1980, 2036)
ax.set_ylim(0, None)
ax.set_ylabel("% of all registered deaths")
ax.set_title("Quality of cause-of-death coding, 1981-2023")
mark_periods(ax, covid=False)
ax.legend(handles=[Line2D([], [], color=C[i], lw=2, label=l) for i, l in enumerate(labs.values())], fontsize=7.5, loc="upper right")
finish(fig, "F09_coding_quality")

# F10 Central Asia context -------------------------------------------------------------------------
# Only Central Asian countries whose recorded years are identical to Kyrgyzstan's (T08b, 02_descriptive_analysis.py)
av = pd.read_csv(os.path.join(TABLES, "T08b_central_asia_data_availability.csv"))
same = av.loc[av.same_years_as_kyrgyzstan, "country"].tolist()
excluded = av.loc[~av.same_years_as_kyrgyzstan]
NAMES = {"KGZ": "Kyrgyzstan", "KAZ": "Kazakhstan", "UZB": "Uzbekistan", "TJK": "Tajikistan", "TKM": "Turkmenistan",
         "WHO_EURO": "WHO European Region"}
COLS = {"KGZ": C[0], "KAZ": C[1], "WHO_EURO": INK2}
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9))
for ax, cause in [(axes[0], "All causes"), (axes[1], "Ischaemic heart disease")]:
    ends = []
    for i, cty in enumerate(same + ["WHO_EURO"]):
        y = series("sdr", cause, df=ca.assign(age_group="TOTAL")[ca.country == cty]).loc[2000:2022]
        full = y.reindex(range(2000, 2023))
        col = COLS.get(cty, C[2 + i])
        ax.plot(full.index, full.values, color=col, lw=2.6 if cty == "KGZ" else 1.6,
                ls=(0, (4, 2)) if cty == "WHO_EURO" else "-", marker="o", ms=2.2)
        ends.append((y.values[-1], NAMES[cty], col))
    ax.set_ylim(0, max(e[0] for e in ends) * 0 + ax.get_ylim()[1])
    for (v, lab, col), pos in zip(ends, spread([e[0] for e in ends], ax.get_ylim()[1] * 0.07)):
        ax.text(2022.6, pos, lab.replace("WHO European Region", "WHO Europe"), fontsize=7.5, color=col, va="center")
    ax.set_xlim(1999.5, 2029)
    ax.set_xticks([2000, 2005, 2010, 2015, 2020])
    ax.set_title(cause, fontsize=9.5)
axes[0].set_ylabel("Deaths per 100 000 (age-standardised)")
fig.suptitle("Kyrgyzstan vs Central Asian countries with identical years of data, 2000-2022",
             fontsize=10.5, fontweight="bold", x=0.02, ha="left")
note = "; ".join(f"{NAMES[r.country]} {r.n_years_2000_2022} of 23 years" for r in excluded.itertuples())
fig.text(0.01, 0.075, f"Excluded because their years differ from Kyrgyzstan's: {note}.", fontsize=6.8, color=INK2)
fig.subplots_adjust(bottom=0.2, top=0.85, wspace=0.28)
finish(fig, "F10_central_asia_same_years")

# F11 rank history (bump chart) -----------------------------------------------------------------
rh = pd.read_csv(os.path.join(TABLES, "T02_rank_history_2000_2023.csv")).set_index("cause_short")
yrs = [str(y) for y in range(2000, 2024)]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
show = [s for _, s in TOP5] + ["Road traffic (motor vehicle)", "Tuberculosis", "COVID-19"]
for i, s in enumerate(show):
    r = rh.loc[s, yrs].astype(float).clip(upper=12.5)
    col = C[i] if i < 5 else ["#9e9d98", "#b9b8b2", "#6e6d68"][i - 5]
    ax.plot([int(y) for y in yrs], r.values, color=col, marker="o", ms=3.5, lw=2 if i < 5 else 1.4)
    last = r.dropna()
    ax.text(int(last.index[-1]) + 0.4, min(last.values[-1], 12.5), s, fontsize=7.5, color=INK, va="center")
ax.set_ylim(12.8, 0.5)
ax.set_yticks(range(1, 13))
ax.set_xlim(1999.5, 2030)
ax.set_ylabel("Rank by registered deaths")
ax.set_title("How the leading causes changed rank, 2000-2023")
ax.grid(axis="x", visible=False)
fig.text(0.01, 0.04, "Specific causes only; ranks below 12 are drawn at the bottom edge.", fontsize=7, color=INK2)
fig.subplots_adjust(bottom=0.15)
finish(fig, "F11_rank_history")
print("figures written to", FIG)
