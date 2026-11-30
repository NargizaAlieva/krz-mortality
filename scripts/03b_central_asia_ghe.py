"""
Task 1 - Step 3b: Kyrgyzstan compared with all five Central Asian countries using WHO Global Health
Estimates (GHE) 2000-2023 and WHO life expectancy.

Why a second comparison: registered deaths (HFA-MDB) cover the same 23 years only for Kyrgyzstan and
Kazakhstan (T08b). Uzbekistan, Tajikistan and Turkmenistan do not report every year, so their registered
series cannot be compared on equal terms. WHO GHE are modelled by one method for every country and year,
so all five countries can be compared for 2000-2023 without gaps. They are estimates, not registrations.

Inputs  data/raw/ghe_timeseries/   (see SOURCE.txt there)
        data/clean/mdb_kgz_long.csv, data/clean/mdb_ca_panel.csv   (registered deaths, for validation)
Outputs data/clean/ghe_ca_timeseries_long.csv   all causes, all ages, 5 countries x 3 sexes x 2000-2023
        data/clean/ghe_ca_asdr.csv              age-standardised death rates (15 causes)
        data/clean/who_ca_life_expectancy.csv   life expectancy and HALE at birth
        tables/T10a-T10f, figures/F10b-F10e

Age standardisation: direct method, European standard population (1976), the same standard as the
age-standardised rates (SDR) of the WHO European Mortality Database, so GHE and MDB rates are comparable.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "ghe_timeseries")
CLEAN, TABLES, FIG = (os.path.join(ROOT, d) for d in ("data/clean", "tables", "figures"))

COUNTRIES = ["KGZ", "KAZ", "UZB", "TJK", "TKM"]
NAMES = {"KGZ": "Kyrgyzstan", "KAZ": "Kazakhstan", "UZB": "Uzbekistan", "TJK": "Tajikistan", "TKM": "Turkmenistan"}
SEX = {"TOTAL": "both", "MALE": "male", "FEMALE": "female",
       "SEX_BTSX": "both", "SEX_MLE": "male", "SEX_FMLE": "female"}

# European standard population 1976 (per 100 000), mapped to GHE age-group codes
ESP = {"Y0T1": 1600, "Y1T4": 6400, "Y5T9": 7000, "Y10T14": 7000, "Y15T19": 7000, "Y20T24": 7000,
       "Y25T29": 7000, "Y30T34": 7000, "Y35T39": 7000, "Y40T44": 7000, "Y45T49": 7000, "Y50T54": 7000,
       "Y55T59": 6000, "Y60T64": 5000, "Y65T69": 4000, "Y70T74": 3000, "Y75T79": 2000, "Y80T84": 1000,
       "Y_GE85": 1000}
assert sum(ESP.values()) == 100000

CAUSE_SHORT = {0: "All causes", 1130: "Ischaemic heart disease", 1140: "Stroke", 1230: "Cirrhosis of the liver",
               1180: "COPD", 390: "Lower respiratory infections", 640: "Stomach cancer", 680: "Lung cancer",
               700: "Breast cancer", 800: "Diabetes mellitus", 30: "Tuberculosis", 1530: "Road injury",
               1610: "Self-harm", 1620: "Interpersonal violence", 395: "COVID-19"}
SNAP_YEARS = [2000, 2005, 2010, 2015, 2019, 2021, 2023]


def save(df, name):
    df.to_csv(os.path.join(TABLES, name), index=False)
    return df


def aapc(y: pd.Series, start, end):
    """Average annual percent change from a log-linear OLS fit, with 95% CI (same as 02_descriptive_analysis)."""
    y = y.loc[start:end].dropna()
    y = y[y > 0]
    if len(y) < 5:
        return np.nan, np.nan, np.nan
    r = stats.linregress(y.index.values, np.log(y.values))
    t = stats.t.ppf(0.975, len(y) - 2)
    f = lambda b: 100 * (np.exp(b) - 1)
    return f(r.slope), f(r.slope - t * r.stderr), f(r.slope + t * r.stderr)


# ---------------------------------------------------------------------------------------------
# 1. Clean datasets
# ---------------------------------------------------------------------------------------------
REN = {"DIM_COUNTRY_CODE": "country", "DIM_YEAR_CODE": "year", "DIM_AGEGROUP_CODE": "age_group",
       "DIM_SEX_CODE": "sex", "DIM_GHECAUSE_CODE": "cause_code", "DIM_GHECAUSE_TITLE": "cause",
       "FLAG_LEVEL": "level", "FLAG_RANKABLE": "rankable", "ATTR_POPULATION_NUMERIC": "population",
       "VAL_DTHS_COUNT_NUMERIC": "deaths", "VAL_DTHS_COUNT_LOW": "deaths_low",
       "VAL_DTHS_COUNT_HIGH": "deaths_high", "VAL_DTHS_RATE100K_NUMERIC": "crude_rate"}

tot = pd.read_csv(os.path.join(RAW, "GHE_FULL_CentralAsia_2000_2023_allages_allcauses.csv")).rename(columns=REN)
tot["sex"] = tot["sex"].map(SEX)
tot = tot.drop(columns="age_group").sort_values(["country", "cause_code", "sex", "year"])
tot.to_csv(os.path.join(CLEAN, "ghe_ca_timeseries_long.csv"), index=False)

age = pd.read_csv(os.path.join(RAW, "GHE_FULL_CentralAsia_2000_2023_byage_15causes.csv")).rename(columns=REN)
age["sex"] = age["sex"].map(SEX)
age = age[age["age_group"].isin(ESP)].copy()                     # drop overlapping D0T27, M1T11, TOTAL
assert age.groupby(["country", "year", "sex", "cause_code"]).size().eq(len(ESP)).all(), "missing age groups"
age["w"] = age["age_group"].map(ESP)
age["wrate"] = age["deaths"] / age["population"] * age["w"]
asdr = (age.groupby(["country", "cause_code", "sex", "year"])["wrate"].sum() / 100000 * 1e5).rename("asdr").reset_index()
asdr["cause"] = asdr["cause_code"].map(CAUSE_SHORT)
asdr = asdr[["country", "cause_code", "cause", "sex", "year", "asdr"]].sort_values(["country", "cause_code", "sex", "year"])
asdr.to_csv(os.path.join(CLEAN, "ghe_ca_asdr.csv"), index=False)

le_rows = []
for ind, col in [("WHOSIS_000001", "life_expectancy"), ("WHOSIS_000002", "hale")]:
    d = pd.DataFrame(json.load(open(os.path.join(RAW, f"GHO_{ind}_CentralAsia.json"), encoding="utf-8"))["value"])
    d = d.rename(columns={"SpatialDim": "country", "TimeDim": "year", "Dim1": "sex", "NumericValue": col})
    d["sex"] = d["sex"].map(SEX)
    le_rows.append(d[["country", "sex", "year", col]].set_index(["country", "sex", "year"]))
le = pd.concat(le_rows, axis=1).reset_index().sort_values(["country", "sex", "year"])
le.to_csv(os.path.join(CLEAN, "who_ca_life_expectancy.csv"), index=False)


def A(country, cause_code, sex="both"):
    q = asdr[(asdr.country == country) & (asdr.cause_code == cause_code) & (asdr.sex == sex)]
    return q.set_index("year")["asdr"]


# ---------------------------------------------------------------------------------------------
# 2. Validation: GHE age-standardised rates vs registered MDB SDR (same European standard)
# ---------------------------------------------------------------------------------------------
ca = pd.read_csv(os.path.join(CLEAN, "mdb_ca_panel.csv"))
MAP_MDB = {0: "All causes", 1130: "Ischaemic heart disease", 1140: "Cerebrovascular diseases"}
val = []
for cty in COUNTRIES:
    for code, mcause in MAP_MDB.items():
        reg = ca[(ca.country == cty) & (ca.metric == "sdr") & (ca.cause == mcause) & (ca.sex == "both")].set_index("year")["value"]
        g = A(cty, code)
        for yr in sorted(set(reg.dropna().index) & set(g.index)):
            val.append({"country": cty, "cause": CAUSE_SHORT[code], "year": yr, "ghe_asdr": g[yr],
                        "registered_sdr": reg[yr], "ratio_ghe_to_registered": g[yr] / reg[yr]})
val = pd.DataFrame(val)
save(val.round(3), "T10f_ghe_vs_registered_sdr.csv")

# registration completeness: GHE all-cause deaths / registered all-cause deaths
reg_d = ca[(ca.metric == "deaths") & (ca.cause == "All causes") & (ca.sex == "both")].set_index(["country", "year"])["value"]
ghe_d = tot[(tot.cause_code == 0) & (tot.sex == "both")].set_index(["country", "year"])["deaths"]
comp = pd.concat([ghe_d.rename("ghe_estimated_deaths"), reg_d.rename("registered_deaths")], axis=1, join="inner").reset_index()
comp = comp[comp.country.isin(COUNTRIES)]
comp["ratio_estimated_to_registered"] = comp.ghe_estimated_deaths / comp.registered_deaths
save(comp.round(3), "T10e_ca_registration_completeness.csv")

# ---------------------------------------------------------------------------------------------
# 3. Tables
# ---------------------------------------------------------------------------------------------
rows = []
for code in CAUSE_SHORT:
    if code == 395:
        continue
    for sex in ("both", "male", "female"):
        r23 = {c: A(c, code, sex).get(2023) for c in COUNTRIES}
        order = sorted(COUNTRIES, key=lambda c: -r23[c])
        for cty in COUNTRIES:
            y = A(cty, code, sex)
            a, lo, hi = aapc(y, 2000, 2019)
            rows.append({"country": cty, "cause": CAUSE_SHORT[code], "sex": sex,
                         **{f"asdr_{yr}": y.get(yr) for yr in SNAP_YEARS},
                         "pct_change_2000_2023": 100 * (y[2023] / y[2000] - 1),
                         "aapc_2000_2019": a, "aapc_2000_2019_lo": lo, "aapc_2000_2019_hi": hi,
                         "rank_among_5_in_2023": order.index(cty) + 1,
                         "ratio_to_kyrgyzstan_2023": y[2023] / A("KGZ", code, sex)[2023]})
t10a = save(pd.DataFrame(rows).round(2), "T10a_ca_ghe_asdr_trends.csv")

# top-5 causes by estimated deaths (GHE rankable causes = mutually exclusive, WHO ranking rule)
top = []
rk = tot[(tot.rankable == 1) & (tot.sex == "both")]
allc = tot[(tot.cause_code == 0) & (tot.sex == "both")].set_index(["country", "year"])["deaths"]
for cty in COUNTRIES:
    for yr in (2000, 2019, 2023):
        q = rk[(rk.country == cty) & (rk.year == yr)].nlargest(5, "deaths")
        for i, r in enumerate(q.itertuples(), 1):
            top.append({"country": cty, "year": yr, "rank": i, "cause": r.cause, "deaths": r.deaths,
                        "pct_of_all_deaths": 100 * r.deaths / allc[(cty, yr)]})
save(pd.DataFrame(top).round(2), "T10b_ca_ghe_top5_causes.csv")

le_tbl = le[le.year.isin(SNAP_YEARS)].pivot_table(index=["country", "sex"], columns="year",
                                                  values=["life_expectancy", "hale"])
le_tbl.columns = [f"{m}_{y}" for m, y in le_tbl.columns]
le_tbl = le_tbl.reset_index()
le_tbl["le_gain_2000_2023"] = le_tbl.life_expectancy_2023 - le_tbl.life_expectancy_2000
le_tbl["years_in_ill_health_2023"] = le_tbl.life_expectancy_2023 - le_tbl.hale_2023
save(le_tbl.round(2), "T10c_ca_life_expectancy.csv")

sx = []
for code in (0, 1130, 1140, 1230, 1180, 1530, 1610):
    for cty in COUNTRIES:
        m, f = A(cty, code, "male"), A(cty, code, "female")
        sx.append({"country": cty, "cause": CAUSE_SHORT[code],
                   "rate_ratio_m_f_2000": m[2000] / f[2000], "rate_ratio_m_f_2023": m[2023] / f[2023],
                   "asdr_male_2023": m[2023], "asdr_female_2023": f[2023]})
save(pd.DataFrame(sx).round(2), "T10d_ca_sex_ratio.csv")

# ---------------------------------------------------------------------------------------------
# 4. Figures (same style as 03_figures.py)
# ---------------------------------------------------------------------------------------------
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]       # validated categorical order
COL = dict(zip(COUNTRIES, C))                                       # colour follows the country
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
})
SRC = "Source: WHO Global Health Estimates 2000-2023 (modelled estimates); age-standardised to the European standard population."


def finish(fig, name, source=SRC):
    fig.text(0.01, 0.005, source, fontsize=7, color=INK2, ha="left", va="bottom")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def spread(values, gap):
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def country_lines(ax, series_by_country, fmt="{:.0f}", gap_frac=0.075):
    ends = []
    for cty in COUNTRIES:
        y = series_by_country[cty]
        ax.plot(y.index, y.values, color=COL[cty], lw=2.6 if cty == "KGZ" else 1.6, zorder=3 if cty == "KGZ" else 2)
        ends.append((y.values[-1], cty))
    lo, hi = ax.get_ylim()
    pos = spread([e[0] for e in ends], (hi - lo) * gap_frac)
    for (v, cty), p in zip(ends, pos):
        ax.text(2023.6, p, f"{NAMES[cty]} {fmt.format(v)}", fontsize=7, color=INK, va="center")
    ax.set_xlim(1999.5, 2031.5)
    ax.set_xticks([2000, 2005, 2010, 2015, 2020])
    ax.axvspan(2019.5, 2021.5, color=GRID, alpha=0.6, lw=0)


LEGEND = [Line2D([], [], color=COL[c], lw=2.6 if c == "KGZ" else 1.6, label=NAMES[c]) for c in COUNTRIES]

# F10b age-standardised trends: all causes, IHD, stroke --------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(10, 3.9))
for ax, code in zip(axes, (0, 1130, 1140)):
    country_lines(ax, {c: A(c, code) for c in COUNTRIES})
    ax.set_ylim(0, None)
    lo, hi = ax.get_ylim()
    ax.text(2020.5, hi, "COVID", fontsize=7, color=INK2, va="top", ha="center")
    ax.set_title(CAUSE_SHORT[code], fontsize=9.5)
axes[0].set_ylabel("Deaths per 100 000 (age-standardised)")
fig.legend(handles=LEGEND, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=8)
fig.suptitle("Kyrgyzstan and the other Central Asian countries, WHO estimates 2000-2023", y=1.09, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
finish(fig, "F10b_ca_ghe_asdr_trends")

# F10c life expectancy by sex ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, sex in zip(axes, ("male", "female")):
    s = {c: le[(le.country == c) & (le.sex == sex)].set_index("year")["life_expectancy"] for c in COUNTRIES}
    ax.set_ylim(58, 80)
    country_lines(ax, s, fmt="{:.1f}", gap_frac=0.045)
    ax.text(2020.5, 80, "COVID", fontsize=7, color=INK2, va="top", ha="center")
    ax.set_title({"male": "Men", "female": "Women"}[sex], fontsize=9.5)
axes[0].set_ylabel("Life expectancy at birth (years)")
fig.legend(handles=LEGEND, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=8)
fig.suptitle("Life expectancy at birth, Central Asia, 2000-2023", y=1.09, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
finish(fig, "F10c_ca_life_expectancy", "Source: WHO Global Health Observatory, life expectancy at birth (WHOSIS_000001), modelled estimates.")

# F10d cause profile 2023: each country's rate relative to the five-country mean (diverging) -----------
codes = [1130, 1140, 1230, 1180, 390, 640, 680, 800, 30, 1530, 1610, 1620]
mat = pd.DataFrame({c: [A(c, k)[2023] for k in codes] for c in COUNTRIES}, index=[CAUSE_SHORT[k] for k in codes])
rel = mat.div(mat.mean(axis=1), axis=0)
div = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#efeeea", "#f4a37f", "#c2410c"])
fig, ax = plt.subplots(figsize=(7.2, 4.6))
im = ax.imshow(np.log2(rel.values), cmap=div, norm=TwoSlopeNorm(0, -1.5, 1.5), aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        lv = np.log2(rel.values[i, j])
        ax.text(j, i, f"{mat.values[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(lv) > 0.9 else INK)
ax.set_xticks(range(len(COUNTRIES)))
ax.set_xticklabels([NAMES[c] for c in COUNTRIES], fontsize=8)
ax.set_yticks(range(len(codes)))
ax.set_yticklabels(mat.index, fontsize=8)
ax.grid(False)
ax.set_title("Cause-specific mortality in 2023 relative to the Central Asian average")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[-1.5, -1, 0, 1, 1.5])
cb.ax.set_yticklabels(["0.35x", "0.5x", "average", "2x", "2.8x"], fontsize=7)
cb.outline.set_visible(False)
fig.text(0.01, 0.045, "Numbers: age-standardised deaths per 100 000 (both sexes). Colour: ratio to the mean of the five countries.",
         fontsize=7, color=INK2)
fig.subplots_adjust(bottom=0.14)
finish(fig, "F10d_ca_cause_profile_2023")

# F10e registration completeness ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ends = []
for cty in COUNTRIES:
    q = comp[comp.country == cty].set_index("year")["ratio_estimated_to_registered"].reindex(range(2000, 2024))
    ax.plot(q.index, q.values, color=COL[cty], lw=2.6 if cty == "KGZ" else 1.6, marker="o", ms=3)
    last = q.dropna()
    ends.append((last.values[-1], cty, int(last.index[-1])))
ax.axhline(1, color=INK, lw=1)
ax.set_ylim(0.85, None)
lo, hi = ax.get_ylim()
for (v, cty, yr), p in zip(ends, spread([e[0] for e in ends], (hi - lo) * 0.06)):
    ax.text(2023.6, p, f"{NAMES[cty]} ({yr})", fontsize=7.5, color=INK, va="center")
ax.set_xlim(1999.5, 2030.5)
ax.set_ylabel("WHO estimated / registered deaths")
ax.set_title("Completeness of death registration, all causes, 2000-2023")
ax.text(2008.5, 0.985, "1 = registration matches the WHO estimate", fontsize=7, color=INK2, va="top")
ax.legend(handles=LEGEND, loc="upper right", fontsize=7.5, ncol=1)
fig.text(0.01, 0.045, "Gaps: years with no registered data reported to WHO.", fontsize=7, color=INK2)
fig.subplots_adjust(bottom=0.16)
finish(fig, "F10e_ca_registration_completeness",
       "Sources: WHO Global Health Estimates 2000-2023 (estimated deaths); WHO HFA-MDB (registered deaths).")

# ---------------------------------------------------------------------------------------------
print("GHE vs registered SDR, Kyrgyzstan, all causes (ratio):",
      val[(val.country == "KGZ") & (val.cause == "All causes")].ratio_ghe_to_registered.describe()[["min", "50%", "max"]].round(3).to_dict())
print(t10a[(t10a.cause == "All causes") & (t10a.sex == "both")][["country", "asdr_2000", "asdr_2019", "asdr_2023",
                                                                    "pct_change_2000_2023", "rank_among_5_in_2023"]].to_string(index=False))
print("tables T10a-T10f and figures F10b-F10e written")
