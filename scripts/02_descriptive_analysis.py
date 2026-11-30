"""
Task 1 - Step 2: descriptive statistics, leading causes, trends, sex and age comparison,
estimated (GHE) vs registered (MDB) deaths, and data-quality indicators.

Reads data/clean/*.csv (built by 01_build_datasets.py) and writes tables/*.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN, TABLES = os.path.join(ROOT, "data", "clean"), os.path.join(ROOT, "tables")
os.makedirs(TABLES, exist_ok=True)

STUDY_START, STUDY_END = 2000, 2022          # single ICD-10 period, last year with full SDR
RANK_YEAR = 2022
AGE_BANDS = ["0_14", "15_29", "30_44", "45_59", "60_74", "GTE75"]   # non-overlapping SDR bands
AGE_LABEL = {"0_14": "0-14", "15_29": "15-29", "30_44": "30-44", "45_59": "45-59", "60_74": "60-74", "GTE75": "75+"}

mdb = pd.read_csv(os.path.join(CLEAN, "mdb_kgz_long.csv"))
ghe = pd.read_csv(os.path.join(CLEAN, "ghe2023_ca_long.csv"))
ca = pd.read_csv(os.path.join(CLEAN, "mdb_ca_panel.csv"))
sk = pd.read_csv(os.path.join(CLEAN, "statkg_regions_long.csv"))


def save(df, name, index=False):
    df.to_csv(os.path.join(TABLES, name), index=index)
    return df


def series(metric, cause, sex="both", age="TOTAL"):
    q = mdb[(mdb.metric == metric) & (mdb.cause == cause) & (mdb.sex == sex) & (mdb.age_group == age)]
    return q.set_index("year")["value"].sort_index()


def aapc(y: pd.Series, start, end):
    """Average annual percent change from a log-linear fit, with 95% CI."""
    y = y.loc[start:end].dropna()
    y = y[y > 0]
    if len(y) < 5:
        return np.nan, np.nan, np.nan
    r = stats.linregress(y.index.values, np.log(y.values))
    t = stats.t.ppf(0.975, len(y) - 2)
    f = lambda b: 100 * (np.exp(b) - 1)
    return f(r.slope), f(r.slope - t * r.stderr), f(r.slope + t * r.stderr)


# ---------------------------------------------------------------------------
# 1. Leading causes (registered deaths, specific causes only)
# ---------------------------------------------------------------------------
# Sex-specific causes (cervix, ovary, uterus, prostate, maternal) are published for one sex only,
# with no "both" row; use that single-sex count as the both-sexes total so they are not dropped from ranking.
_d = mdb[mdb.metric == "deaths"]
_has_both = set(_d.loc[_d.sex == "both", "cause"])
_single = _d[~_d.cause.isin(_has_both)].assign(sex="both")
deaths = pd.concat([_d[_d.sex == "both"], _single], ignore_index=True)
spec = deaths[deaths.cause_role == "specific"].pivot_table(index=["cause", "cause_short"], columns="year", values="value")
allc = series("deaths", "All causes")

rank_tbl = (spec[RANK_YEAR].dropna().sort_values(ascending=False).head(10).reset_index()
            .rename(columns={RANK_YEAR: "deaths"}))
rank_tbl["pct_of_all_deaths"] = 100 * rank_tbl["deaths"] / allc[RANK_YEAR]
rank_tbl["sdr_per_100k"] = [series("sdr", c).get(RANK_YEAR, np.nan) for c in rank_tbl.cause]
rank_tbl["rank_by_sdr"] = rank_tbl["sdr_per_100k"].rank(ascending=False).astype(int)
rank_tbl.insert(0, "rank", range(1, len(rank_tbl) + 1))
save(rank_tbl, "T01_leading_causes_2022.csv")
TOP5 = rank_tbl.head(5)[["cause", "cause_short"]].values.tolist()

# residual / ill-defined groups shown separately (not ranked)
resid = deaths[deaths.cause_role == "residual"].pivot_table(index="cause_short", columns="year", values="value")
resid_tbl = pd.DataFrame({"deaths_2022": resid[RANK_YEAR], "pct_of_all_2022": 100 * resid[RANK_YEAR] / allc[RANK_YEAR]})
save(resid_tbl.reset_index(), "T01b_residual_groups_2022.csv")

# rank of each top-5 cause across years (how leading causes changed)
ranks = spec.loc[:, STUDY_START:2023].rank(ascending=False, method="min")
rank_hist = ranks.reset_index().set_index("cause_short").drop(columns="cause")
top_ever = sorted(set(ranks[ranks <= 5].dropna(how="all").index.get_level_values(1)))
save(rank_hist.loc[top_ever].astype("Int64").reset_index(), "T02_rank_history_2000_2023.csv")

# ---------------------------------------------------------------------------
# 2. Trends of the top-5 (age-standardised rates)
# ---------------------------------------------------------------------------
rows = []
for cause, short in [["All causes", "All causes"]] + TOP5:
    for sex in ["both", "male", "female"]:
        y = series("sdr", cause, sex)
        a, lo, hi = aapc(y, STUDY_START, 2019)
        a2, lo2, hi2 = aapc(y, STUDY_START, STUDY_END)
        rows.append({
            "cause": short, "sex": sex,
            **{f"sdr_{yr}": y.get(yr, np.nan) for yr in (2000, 2005, 2010, 2015, 2019, 2022)},
            "pct_change_2000_2022": 100 * (y.get(2022) / y.get(2000) - 1),
            "aapc_2000_2019": a, "aapc_2000_2019_lo": lo, "aapc_2000_2019_hi": hi,
            "aapc_2000_2022": a2, "aapc_2000_2022_lo": lo2, "aapc_2000_2022_hi": hi2,
            "peak_year": y.loc[STUDY_START:STUDY_END].idxmax(),
            "peak_sdr": y.loc[STUDY_START:STUDY_END].max(),
        })
save(pd.DataFrame(rows).round(2), "T03_top5_trends_sdr.csv")

# descriptive statistics over the study period (both sexes, SDR and deaths)
desc = []
for cause, short in [["All causes", "All causes"]] + TOP5:
    for metric in ("sdr", "deaths"):
        y = series(metric, cause).loc[STUDY_START:STUDY_END]
        desc.append({"cause": short, "metric": metric, "n_years": y.count(), "mean": y.mean(), "sd": y.std(),
                     "min": y.min(), "year_min": y.idxmin(), "max": y.max(), "year_max": y.idxmax(),
                     "cv_pct": 100 * y.std() / y.mean()})
save(pd.DataFrame(desc).round(2), "T04_descriptive_statistics_2000_2022.csv")

# ---------------------------------------------------------------------------
# 3. Sex comparison
# ---------------------------------------------------------------------------
sexrows = []
for cause, short in [["All causes", "All causes"]] + TOP5:
    m, f = series("sdr", cause, "male"), series("sdr", cause, "female")
    for yr in (2000, 2010, 2019, 2022):
        sexrows.append({"cause": short, "year": yr, "sdr_male": m.get(yr), "sdr_female": f.get(yr),
                        "rate_ratio_m_f": m.get(yr) / f.get(yr), "rate_difference": m.get(yr) - f.get(yr)})
save(pd.DataFrame(sexrows).round(2), "T05_sex_comparison.csv")

# registered deaths by sex, latest full year
dsex = mdb[(mdb.metric == "deaths") & (mdb.year == RANK_YEAR) & mdb.cause.isin(["All causes"] + [c for c, _ in TOP5])]
save(dsex.pivot_table(index="cause_short", columns="sex", values="value").reset_index(), "T05b_deaths_by_sex_2022.csv")

# ---------------------------------------------------------------------------
# 4. Age comparison
# ---------------------------------------------------------------------------
agerows = []
for cause, short in [["All causes", "All causes"]] + TOP5:
    for age in AGE_BANDS:
        for sex in ("both", "male", "female"):
            y = series("sdr", cause, sex, age)
            agerows.append({"cause": short, "age_band": AGE_LABEL[age], "sex": sex,
                            "sdr_2000": y.get(2000), "sdr_2019": y.get(2019), "sdr_2022": y.get(2022),
                            "pct_change_2000_2022": 100 * (y.get(2022) / y.get(2000) - 1) if y.get(2000) else np.nan})
age_tbl = pd.DataFrame(agerows)
mf = age_tbl.pivot_table(index=["cause", "age_band"], columns="sex", values="sdr_2022")
age_tbl = age_tbl.merge((mf["male"] / mf["female"]).rename("rate_ratio_m_f_2022").reset_index(), on=["cause", "age_band"])
save(age_tbl.round(2), "T06_age_comparison.csv")

# ---------------------------------------------------------------------------
# 5. Estimated (WHO GHE 2023) vs registered (MDB 2023) deaths
# ---------------------------------------------------------------------------
MAP = [("All Causes", "All causes"), ("Ischaemic heart disease", "Ischaemic heart disease"),
       ("Stroke", "Cerebrovascular diseases"), ("Cirrhosis of the liver", "Chronic liver disease and cirrhosis"),
       ("Chronic obstructive pulmonary disease", "Chronic lower respiratory diseases"),
       ("Lower respiratory infections", "Pneumonia"), ("Stomach cancer", "Malignant neoplasm of stomach"),
       ("Trachea, bronchus, lung cancers", "Malignant neoplasm of trachea, bronchus and lung"),
       ("Road injury", "Motor vehicle traffic accidents"), ("Self-harm", "Suicide and intentional self-harm"),
       ("Interpersonal violence", "Homicide and assault"), ("Diabetes mellitus", "Diabetes mellitus"),
       ("Tuberculosis", "Tuberculosis"), ("Breast cancer", "Malignant neoplasm of breast"),
       ("COVID-19", "COVID-19")]
g23 = ghe[(ghe.country == "KGZ") & (ghe.age_group == "ALLAges")]
cmp = []
for gc, mc in MAP:
    for sex in ("both", "male", "female"):
        gr = g23[(g23.cause == gc) & (g23.sex == sex)].iloc[0]
        reg = mdb[(mdb.metric == "deaths") & (mdb.cause == mc) & (mdb.sex == sex) & (mdb.year == 2023)]["value"]
        reg = reg.iloc[0] if len(reg) else np.nan
        cmp.append({"ghe_cause": gc, "mdb_cause": mc, "sex": sex, "ghe_estimated": gr.deaths,
                    "ghe_low": gr.deaths_low, "ghe_high": gr.deaths_high, "registered_2023": reg,
                    "ratio_est_to_reg": gr.deaths / reg if reg else np.nan,
                    "excess_pct": 100 * (gr.deaths / reg - 1) if reg else np.nan,
                    "registered_inside_ghe_interval": gr.deaths_low <= reg <= gr.deaths_high if reg == reg else np.nan})
save(pd.DataFrame(cmp).round(2), "T07_estimated_vs_registered_2023.csv")

# ---------------------------------------------------------------------------
# 6. Central Asia context
# ---------------------------------------------------------------------------
# Central Asian countries are compared with Kyrgyzstan ONLY if their recorded years are identical to
# Kyrgyzstan's (2000-2022, all 23 years). Countries with gaps (Uzbekistan, Tajikistan, Turkmenistan) are
# excluded, so every value in the comparison refers to the same years for every country.
#   T08a - SDR series 2000-2022 of Kyrgyzstan, the selected countries and the WHO European Region
#   T08b - data availability of all five Central Asian countries (why the others are excluded)
CENTRAL_ASIA = ["KGZ", "KAZ", "UZB", "TJK", "TKM"]
COMPARE_CAUSES = ["All causes", "Ischaemic heart disease", "Stroke (cerebrovascular)"]


def sdr_years(cty, cause="All causes"):
    y = ca[(ca.country == cty) & (ca.metric == "sdr") & (ca.cause_short == cause) & (ca.sex == "both")]
    return y.set_index("year")["value"].sort_index().loc[STUDY_START:STUDY_END].dropna()


KGZ_YEARS = list(sdr_years("KGZ").index)
avail = []
for cty in CENTRAL_ASIA:
    yrs = list(sdr_years(cty).index)
    avail.append({"country": cty, "n_years_2000_2022": len(yrs), "first_year": min(yrs), "last_year": max(yrs),
                  "missing_years_vs_kyrgyzstan": " ".join(str(v) for v in sorted(set(KGZ_YEARS) - set(yrs))),
                  "same_years_as_kyrgyzstan": yrs == KGZ_YEARS})
avail = pd.DataFrame(avail)
save(avail, "T08b_central_asia_data_availability.csv")
SAME_YEARS = avail.loc[avail.same_years_as_kyrgyzstan, "country"].tolist() + ["WHO_EURO"]

rows = []
for cty in SAME_YEARS:
    for cause in COMPARE_CAUSES:
        y = sdr_years(cty, cause)
        assert list(y.index) == KGZ_YEARS or cause != "All causes", f"{cty}: years differ from Kyrgyzstan"
        r = {"country": cty, "cause": cause}
        r.update({f"sdr_{yr}": y.get(yr) for yr in [2000, 2005, 2010, 2015, 2019, 2022]})
        r["pct_change_2000_2022"] = 100 * (y.get(2022) / y.get(2000) - 1) if y.get(2000) else np.nan
        r["ratio_to_kyrgyzstan_2022"] = y.get(2022) / sdr_years("KGZ", cause).get(2022)
        rows.append(r)
save(pd.DataFrame(rows).round(2), "T08a_central_asia_same_years.csv")

g_ca = ghe[(ghe.age_group == "ALLAges") & (ghe.sex == "both") & (ghe.rankable == 1)]
ghe_top = (g_ca.sort_values("crude_rate", ascending=False).groupby("country").head(5)
           [["country", "cause", "deaths", "crude_rate"]])
ghe_top["rank"] = ghe_top.groupby("country").cumcount() + 1
save(ghe_top, "T09_ghe2023_top5_central_asia.csv")

# ---------------------------------------------------------------------------
# 7. Data quality indicators
# ---------------------------------------------------------------------------
# coverage of the main metrics by year
cov = (mdb[mdb.metric.isin(["deaths", "sdr", "crude_rate", "population"])]
       .groupby(["year", "metric"])["measure_code"].nunique().unstack(fill_value=0))
save(cov.reset_index(), "Q01_coverage_by_year.csv")

# ill-defined / residual shares over time
qrows = []
for yr in range(1981, 2024):
    tot = allc.get(yr)
    if tot is None or np.isnan(tot):
        continue
    r = {"year": yr, "all_deaths": tot}
    for c, col in [("Symptoms, signs, abnormal findings, ill-defined causes", "pct_ill_defined"),
                   ("Pulmonary heart disease and other heart diseases", "pct_other_heart_residual"),
                   ("Sudden and unattended death, cause unknown", "pct_sudden_unknown"),
                   ("Events of undetermined intent", "pct_undetermined_intent")]:
        v = series("deaths", c).get(yr, np.nan)
        r[col] = 100 * v / tot
    qrows.append(r)
icd = series("icd_version", "ICD version")
q2 = pd.DataFrame(qrows)
q2["icd_version"] = q2.year.map(icd)
save(q2.round(2), "Q02_ill_defined_and_residual_shares.csv")

# ICD-9 -> ICD-10 break: change 1999 -> 2000 versus typical year-to-year change
brk = []
for cause, short in [["All causes", "All causes"]] + TOP5 + [["Pulmonary heart disease and other heart diseases", "Other heart diseases (residual)"],
                                                          ["Symptoms, signs, abnormal findings, ill-defined causes", "Ill-defined causes"]]:
    y = series("sdr", cause)
    ch = 100 * y.pct_change()
    typical = ch.loc[2001:2019].abs().median()
    brk.append({"cause": short, "sdr_1999": y.get(1999), "sdr_2000": y.get(2000), "pct_change_1999_2000": ch.get(2000),
                "median_abs_annual_change_2001_2019": typical,
                "break_ratio": abs(ch.get(2000)) / typical if typical else np.nan})
save(pd.DataFrame(brk).round(2), "Q03_icd_transition_check.csv")

# registered totals: NSC KR (stat.kg) vs WHO MDB
nat = sk[(sk.region == "Kyrgyz Republic") & (sk.cause_chapter == "Death from all causes")].set_index("year")["deaths"]
save(pd.DataFrame({"statkg": nat, "mdb": allc.reindex(nat.index)}).assign(diff=lambda d: d.statkg - d.mdb).reset_index(),
     "Q04_statkg_vs_mdb_totals.csv")

# regional ill-defined share (stat.kg)
rg = sk.pivot_table(index=["region", "year"], columns="cause_chapter", values="deaths")
ill = "Symptoms, signs and abnormal clinicaland laboratory findings, not elsewhere classified"
save((100 * rg[ill] / rg["Death from all causes"]).unstack().round(2).reset_index(), "Q05_regional_ill_defined_pct.csv")

print("Top-5 leading causes (registered deaths, %d):" % RANK_YEAR)
print(rank_tbl.head(5)[["rank", "cause_short", "deaths", "pct_of_all_deaths", "sdr_per_100k"]].round(1).to_string(index=False))
print("tables written to", TABLES)
