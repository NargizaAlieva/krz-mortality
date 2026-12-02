"""Build site/data.js for the project website from the project's own tables (no recomputation).

Every number on the site comes from data/clean/*.csv or tables/*.csv written by scripts 01-15.
Output: site/data.js  (window.KGZ = {...}); loaded with <script src="data.js">, so the site also works
when site/index.html is opened directly from disk.
Usage: python scripts/16_build_site_data.py
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C, T, OUT = ROOT / "data/clean", ROOT / "tables", ROOT / "site"
OUT.mkdir(exist_ok=True)


def r(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


D = {}
# ---------------------------------------------------------------- Task 1
mdb = pd.read_csv(C / "mdb_kgz_long.csv")
lead = pd.read_csv(T / "T01_leading_causes_2022.csv")
top5 = lead.head(5)[["cause", "cause_short"]].values.tolist()


def series(cause, sex="both", metric="sdr", age="TOTAL", y0=2000, y1=2022):
    q = mdb[(mdb.metric == metric) & (mdb.cause == cause) & (mdb.sex == sex) & (mdb.age_group == age)]
    s = q.set_index("year").value.sort_index().loc[y0:y1]
    return [r(s.get(y)) for y in range(y0, y1 + 1)]


KEYS = {"All causes": "all", "Ischaemic heart disease": "ihd", "Cerebrovascular diseases": "stroke",
        "Chronic liver disease and cirrhosis": "liver", "Chronic lower respiratory diseases": "clrd",
        "Pneumonia": "pneumonia"}
D["trend_years"] = list(range(2000, 2023))
D["trends"] = {KEYS[c]: {s: series(c, s) for s in ("both", "male", "female")} for c in KEYS}
D["allcause_long"] = {"years": list(range(1981, 2023)), **{s: series("All causes", s, y0=1981) for s in ("both", "male", "female")}}
D["leading"] = [dict(rank=int(x["rank"]), cause=x.cause_short, deaths=int(x.deaths), pct=r(x.pct_of_all_deaths), sdr=r(x.sdr_per_100k))
                for _, x in lead.iterrows()]
D["deaths_2022"] = int(series("All causes", metric="deaths", y0=2022)[0])
tr = pd.read_csv(T / "T03_top5_trends_sdr.csv")
D["aapc"] = [dict(cause=x.cause, sex=x.sex, sdr2000=r(x.sdr_2000), sdr2022=r(x.sdr_2022), pct=r(x.pct_change_2000_2022),
                  aapc=r(x.aapc_2000_2019, 2), lo=r(x.aapc_2000_2019_lo, 2), hi=r(x.aapc_2000_2019_hi, 2))
             for _, x in tr.iterrows()]
ag = pd.read_csv(T / "T06_age_comparison.csv")
a = ag[ag.cause == "All causes"]
D["age"] = [dict(band=b, both2000=r(g[g.sex == "both"].sdr_2000.iloc[0]), both2022=r(g[g.sex == "both"].sdr_2022.iloc[0]),
                 male=r(g[g.sex == "male"].sdr_2022.iloc[0]), female=r(g[g.sex == "female"].sdr_2022.iloc[0]),
                 ratio=r(g[g.sex == "both"].rate_ratio_m_f_2022.iloc[0], 2))
            for b, g in a.groupby("age_band", sort=False)]
ev = pd.read_csv(T / "T07_estimated_vs_registered_2023.csv")
ev = ev[(ev.sex == "both") & ~ev.ghe_cause.isin(["All Causes", "COVID-19"])]
D["est_vs_reg"] = [dict(cause=x.ghe_cause, reg=int(x.registered_2023), est=r(x.ghe_estimated, 0), lo=r(x.ghe_low, 0),
                        hi=r(x.ghe_high, 0), ratio=r(x.ratio_est_to_reg, 2)) for _, x in ev.sort_values("ratio_est_to_reg", ascending=False).iterrows()]
q2 = pd.read_csv(T / "Q02_ill_defined_and_residual_shares.csv")
D["ill_defined"] = {"years": q2.year.tolist(), "ill": [r(v, 2) for v in q2.pct_ill_defined], "other_heart": [r(v, 2) for v in q2.pct_other_heart_residual]}

# ---------------------------------------------------------------- Central Asia (WHO GHE)
asdr = pd.read_csv(C / "ghe_ca_asdr.csv")
le = pd.read_csv(C / "who_ca_life_expectancy.csv")
CA = ["KGZ", "KAZ", "UZB", "TJK", "TKM"]
D["ca_years"] = list(range(2000, 2024))
D["ca"] = {k: {c: [r(v) for v in asdr[(asdr.country == c) & (asdr.cause_code == code) & (asdr.sex == "both")].sort_values("year").asdr]
               for c in CA} for k, code in [("all", 0), ("ihd", 1130), ("stroke", 1140)]}
D["ca_le"] = {s: {c: [r(v) for v in le[(le.country == c) & (le.sex == s)].sort_values("year").life_expectancy] for c in CA}
              for s in ("both", "male", "female")}
t10a = pd.read_csv(T / "T10a_ca_ghe_asdr_trends.csv")
t10a = t10a[t10a.sex == "both"]
HEAT = ["Ischaemic heart disease", "Stroke", "Cirrhosis of the liver", "COPD", "Lower respiratory infections",
        "Stomach cancer", "Lung cancer", "Diabetes mellitus", "Tuberculosis", "Road injury", "Self-harm", "Interpersonal violence"]
D["ca_heat"] = [dict(cause=c, **{k: r(t10a[(t10a.cause == c) & (t10a.country == k)].asdr_2023.iloc[0]) for k in CA}) for c in HEAT]
comp = pd.read_csv(T / "T10e_ca_registration_completeness.csv")
D["ca_completeness"] = {c: [r(comp[(comp.country == c) & (comp.year == y)].ratio_estimated_to_registered.iloc[0], 3)
                            if ((comp.country == c) & (comp.year == y)).any() else None for y in range(2000, 2024)] for c in CA}

# ---------------------------------------------------------------- Task 2
panel = pd.read_csv(C / "panel_country_sex_year.csv")
kg = panel[(panel.country == "KGZ") & (panel.sex == "both")].set_index("year")
D["t2_actual"] = {"years": list(range(2008, 2023)), **{t: [r(kg[t].get(y)) for y in range(2008, 2023)] for t in ("ihd", "cvd", "allc")}}
pr = pd.read_csv(T / "T2_06_kgz_predictions.csv")
pr = pr[(pr.sex == "both") & (pr.features == "full")]
MODELS = ["persistence", "drift", "linear", "random_forest", "xgboost"]
D["t2_pred"] = {f"{t}_{h}": {"years": g.target_year.tolist(), **{m: [r(v) for v in g[m]] for m in MODELS}}
                for (t, h), g in pr.groupby(["target", "horizon"])}
# every country's test forecasts (both sexes) for the country selector of the forecasts chart
rl = pd.read_csv(C / "predictions_rolling_2018_2022.csv")
rl = rl[(rl.features == "full") & (rl.sex == "both")]
pb = panel[panel.sex == "both"].set_index(["country", "year"])
D["fc_countries"] = {}
for cty, g in rl.groupby("country"):
    act = {t: [r(pb[t].get((cty, y), np.nan)) for y in range(2008, 2023)] for t in ("ihd", "cvd", "allc")}
    D["fc_countries"][cty] = {"name": g.country_name.iloc[0], "actual": act,
                              "pred": {f"{t}_{h}": {"years": q.target_year.astype(int).tolist(), **{m: [r(v) for v in q[m]] for m in MODELS}}
                                       for (t, h), q in g.sort_values("target_year").groupby(["target", "horizon"])}}

# what-if grid (script 18): saved Random Forest, 3 years ahead, Kyrgyzstan
wg = pd.read_csv(T / "S3_whatif_grid.csv")
FACT = ["physicians_100k", "alcohol_l", "obesity_pct", "gdp_pc_usd"]
D["whatif_steps"] = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
D["whatif_now"] = {x.target: r(x.y_t) for _, x in pd.read_csv(T / "T2_05_kgz_forecasts.csv").query("sex == 'both' and forecast_year == 2025").iterrows()}
D["whatif"] = {t: [r(v, 2) for v in g.sort_values(FACT).forecast_2025] for t, g in wg.groupby("target")}
wr = pd.read_csv(T / "S3_whatif_ranges.csv")
D["whatif_ranges"] = {x.factor: dict(now=r(x.kgz_2022, 1), lo=r(x.train_p05, 1), hi=r(x.train_p95, 1)) for _, x in wr[wr.target == "ihd"].iterrows()}

met = pd.read_csv(T / "T2_01_metrics.csv")
pre = met[(met.features == "full") & (met.subset == "all countries, pre-COVID test years 2018-2019")]
D["t2_metrics"] = {f"{t}_{h}": {m: dict(mae=r(g[g.model == m].MAE.iloc[0]), rmse=r(g[g.model == m].RMSE.iloc[0])) for m in MODELS}
                   for (t, h), g in pre.groupby(["target", "horizon"])}
fc = pd.read_csv(T / "T2_05_kgz_forecasts.csv")
fc = fc[fc.sex == "both"]
D["t2_forecast"] = [dict(target=x.target, year=int(x.forecast_year), now=r(x.y_t), drift=r(x.drift), linear=r(x.linear),
                         rf=r(x.random_forest), xgb=r(x.xgboost)) for _, x in fc.iterrows()]
sig = pd.read_csv(T / "T2_02_significance_vs_persistence.csv")
sig = sig[(sig.horizon == 3) & sig.subset.str.contains("pre-COVID")]
D["t2_gain"] = [dict(target=x.target, model=x.model, d=r(x.mae_minus_persistence), lo=r(x.ci95_lo), hi=r(x.ci95_hi), sig=bool(x.significant_at_95))
                for _, x in sig.iterrows()]
rel = pd.read_csv(T / "T2_07_model_reliability_summary.csv")
D["t2_rank"] = [dict(model=x.model, rank=r(x.mean_rank_MAE, 2), worst=r(x.worst_skill_pct)) for _, x in rel.iterrows()]

# ---------------------------------------------------------------- Task 3
gj = json.loads((ROOT / "data/raw/geo_adm2/geoBoundaries-KGZ-ADM2_simplified.geojson").read_text(encoding="utf-8"))
k = np.cos(np.radians(41.5))
lon0, lat1 = 69.2, 43.3
paths = {}
for f in gj["features"]:
    g = f["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    parts = []
    for poly in polys:
        for ring in poly:
            pts, last = [], None
            for lon, lat in ring:
                p = (round((lon - lon0) * k * 100, 1), round((lat1 - lat) * 100, 1))
                if p != last:
                    pts.append(p); last = p
            if len(pts) > 2:
                parts.append("M" + "L".join(f"{x:g},{y:g}" for x, y in pts) + "Z")
    paths[f["properties"]["shapeName"]] = "".join(parts)
per = pd.read_csv(T / "T3_01_district_sdr_periods.csv")
lis = pd.read_csv(T / "T3_03_lisa_clusters.csv")
cl = {s: dict(zip(g.territory, g.cluster_p05)) for s, g in lis.groupby("series")}
D["districts"] = [dict(adm2=x.adm2_name, ru=x.territory, en=x.territory_en, oblast=x.oblast, path=paths[x.adm2_name],
                       p1=r(x.P1_2016_2019), p2=r(x.P2_2022_2023), change=r(x.change_P2_vs_P1_pct),
                       lisa1=cl["P1_2016_2019"][x.territory], lisa2=cl["P2_2022_2023"][x.territory]) for _, x in per.iterrows()]
# rayon card: registered SDR 2016-2025, one-year test forecasts (Task 3, script 11), SHAP of the rayon RF (T3_12)
dp = pd.read_csv(C / "district_panel.csv")
dfc = pd.read_csv(C / "district_forecasts.csv")
s12 = pd.read_csv(T / "T3_12_shap_rayon_values.csv").set_index("territory")
SH_F = [c for c in s12.columns if c not in ("territory_en", "base", "prediction", "observed")]
D["rayon_years"] = sorted(int(y) for y in dp.year.unique())
for d in D["districts"]:
    q = dp[dp.territory == d["ru"]].set_index("year")
    d["ts"] = [r(q.sdr.get(y)) for y in D["rayon_years"]]
    d["changed24"] = bool(q.boundary_changed_2024.any())
    f = dfc[dfc.territory == d["ru"]].sort_values("target_year")
    d["fc"] = [dict(year=int(x.target_year), y=r(x.sdr_next), pers=r(x.persistence), rf=r(x.rf_spatial), lin=r(x.linear_spatial))
               for _, x in f.iterrows()]
    z = s12.loc[d["ru"]]
    d["shap"] = {k2: r(z[k2]) for k2 in SH_F}
    d["shap_pred"], d["shap_obs"] = r(z.prediction), r(z.observed)
D["shap_rayon_base"] = r(s12.base.iloc[0])

# yearly map layers (district_panel: Nacstatkom yearbooks): infant mortality, birth rate, population
for d in D["districts"]:
    q = dp[dp.territory == d["ru"]].set_index("year")
    d["imr_ts"] = [r(q.imr.get(y)) for y in D["rayon_years"]]
    d["cbr_ts"] = [r(q.cbr.get(y)) for y in D["rayon_years"]]
    d["pop_ts"] = [r(q.pop_thous.get(y)) for y in D["rayon_years"]]


def nice_breaks(v, n=7):
    """n-1 class breaks at the quantiles of all rayon-years, rounded to 2 significant digits (fixed across years)."""
    qs = np.quantile(np.asarray(v, float), [i / n for i in range(1, n)])
    return [float(f"{x:.2g}") for x in qs]


D["map_breaks"] = {"sdr": [700, 800, 900, 1000, 1100, 1200], "imr": nice_breaks(dp.imr), "cbr": nice_breaks(dp.cbr),
                   "pop": nice_breaks(dp.pop_thous)}

# causes of death by oblast (Nacstatkom yearbooks, crude rates): share of each ICD class in all deaths
yc = pd.read_csv(C / "yb_cause_rates_region.csv")
OC = {"circ": "Diseases of the circulatory system", "neo": "Neoplasms", "resp": "Diseases of the respiratory system",
      "inj": "Injury, poisoning and other consequences of external causes", "dig": "Diseases of the digestive system",
      "inf": "Certain infectious and parasitic diseases", "ill": "Symptoms, signs and abnormal findings, not elsewhere classified (ill-defined)",
      "covid": "COVID-19"}
tot = yc[yc.cause_class_en == "All causes"].set_index(["region", "year"]).rate_per_100k
D["obl_years"] = sorted(int(y) for y in yc.year.unique())
D["obl_causes"] = {}
for reg, g in yc[yc.region != "Kyrgyz Republic"].groupby("region"):
    gi = g.set_index(["cause_class_en", "year"]).rate_per_100k
    D["obl_causes"][reg] = {k2: [dict(share=r(gi.get((c2, y), np.nan) / tot[(reg, y)] * 100), rate=r(gi.get((c2, y), np.nan)))
                                 for y in D["obl_years"]] for k2, c2 in OC.items()}
kr = yc[yc.region == "Kyrgyz Republic"].set_index(["cause_class_en", "year"]).rate_per_100k
D["obl_kgz"] = {k2: [r(kr.get((c2, y), np.nan) / tot[("Kyrgyz Republic", y)] * 100) for y in D["obl_years"]] for k2, c2 in OC.items()}

# what explains rayon differences (T3_06, T3_07), spread between rayons (T3_05)
cf = pd.read_csv(T / "T3_06_spatial_regression_coefficients.csv")
cf = cf[cf["sample"].isin(["SDR 2016-2019", "SDR 2022-2023"]) & (cf.term != "const")]
D["reg_coef"] = [dict(sample=x["sample"][4:], model=x.model, term=x.term, est=r(x.estimate), se=r(x.se), p=r(x.p, 3))
                 for _, x in cf.iterrows()]
fit = pd.read_csv(T / "T3_07_spatial_regression_fit.csv")
D["reg_fit"] = [dict(sample=x["sample"][4:], model=x.model, aic=r(x.AIC), r2=r(x.pseudo_R2, 2)) for _, x in fit.iterrows()
                if "Tokmok" not in x["sample"]]
sp = pd.read_csv(T / "T3_05_district_spread_by_year.csv")
D["spread"] = [dict(year=int(x.year), min=r(x["min"]), med=r(x["median"]), max=r(x["max"]), ratio=r(x.max_to_min, 2), cv=r(x.cv_pct))
               for _, x in sp.iterrows()]
f9b = pd.read_csv(T / "T3_09_spatial_vs_nonspatial_forecast.csv").set_index("subset")
D["rayon_fc_mae"] = {k2: r(f9b.loc["all test years", f"MAE_{k2}"], 2) for k2 in ["persistence", "rf_spatial", "linear_spatial"]}

D["map_box"] =[round((80.4 - lon0) * k * 100), round((lat1 - 39.1) * 100)]
D["cities"] = [dict(key="bishkek", x=round((74.59 - lon0) * k * 100, 1), y=round((lat1 - 42.87) * 100, 1)),
               dict(key="osh", x=round((72.80 - lon0) * k * 100, 1), y=round((lat1 - 40.53) * 100, 1))]
ob = pd.read_csv(T / "T3_04_oblast_sdr_periods.csv")
D["oblasts"] = [dict(name=x.territory, p1=r(x.P1_2016_2019, 0), covid=r(x.covid_excess_pct), p2=r(x.P2_2022_2023, 0),
                     change=r(x.change_P2_vs_P1_pct)) for _, x in ob.sort_values("P1_2016_2019", ascending=False).iterrows()]
mor = pd.read_csv(T / "T3_02_global_moran.csv")
yr = mor[mor.kind == "year"]
D["moran_years"] = [dict(year=int(x.series), I=r(x.I, 3), p=r(x.p_perm, 3), lo=r(x.sim_q025, 3), hi=r(x.sim_q975, 3)) for _, x in yr.iterrows()]
D["moran_p1"] = r(mor[mor.series == "P1_2016_2019"].I.iloc[0], 2)
shp = pd.read_csv(T / "T3_11_shap_rayon_importance.csv")
D["shap_rayon"] = [dict(feature=x.feature, v=r(x.mean_abs_shap), spatial=x.group.startswith("spatial")) for _, x in shp.iterrows()]
s14 = pd.read_csv(T / "T3_14_shap_task2_ihd_h3.csv")
D["shap_t2"] = [dict(feature=x.feature, v=r(x.mean_abs_shap_pct, 2), kgz=r(x.kgz_shap_pct, 2)) for _, x in s14.iterrows()]
f9 = pd.read_csv(T / "T3_09_spatial_vs_nonspatial_forecast.csv").set_index("subset")
D["t3_forecast"] = {k2: r(f9.loc["all test years", f"MAE_{k2}"]) for k2 in ["persistence", "linear_nonspatial", "linear_spatial", "rf_nonspatial", "rf_spatial"]}

# ---------------------------------------------------------------- Task 4
iv = pd.read_csv(T / "T4_11_kgz_forecast_intervals.csv")
D["t4_kgz"] = [dict(h=int(x.horizon), year=int(x.forecast_year), now=r(x.sdr_2022), point=r(x.point), lo=r(x.nact_lo), hi=r(x.nact_hi),
                    qlo=r(x.qrf_lo), qhi=r(x.qrf_hi)) for _, x in iv.iterrows()]
mc = pd.read_csv(T / "T4_02_main_comparison.csv")
D["t4_methods"] = [dict(period=x.period, method=x.method, cov=r(x.coverage * 100), width=r(x.width_logpts), score=r(x.interval_score))
                   for _, x in mc.iterrows()]

# SHAP base value and prediction for Kyrgyzstan (IHD, 3 years): prediction - sum of contributions = base
fc25 = pd.read_csv(T / "T2_05_kgz_forecasts.csv")
fc25 = fc25[(fc25.target == "ihd") & (fc25.sex == "both") & (fc25.forecast_year == 2025)].iloc[0]
pred = float(np.log(fc25.random_forest / fc25.y_t) * 100)
D["shap_t2_pred"] = r(pred, 2)
D["shap_t2_base"] = r(pred - s14.kgz_shap_pct.sum(), 2)

# do the socio-economic predictors help? (T2_08: MAE with all predictors vs own history only, test 2018-2019)
ab = pd.read_csv(T / "T2_08_predictor_ablation_full_vs_lags.csv")
ab = ab[ab.model.isin(["linear", "random_forest", "xgboost"])]
D["ablation"] = [dict(target=x.target, h=int(x.horizon), model=x.model, full=r(x.full, 2), lags=r(x.lags, 2), pct=float(Decimal(str(x.pct_change_full_vs_lags)).quantize(Decimal("0.1"), ROUND_HALF_UP)))   # half-up, as in the report
                 for _, x in ab.iterrows()]

# ---------------------------------------------------------------- programme simulator (script 17)
s1 = pd.read_csv(T / "S1_simulator_baseline.csv")
s2 = pd.read_csv(T / "S2_simulator_history.csv")
D["sim"] = {tg: {m: [dict(year=int(x.year), kind=x.kind, y=r(x.sdr), lo=r(x.lo), hi=r(x.hi), deaths=r(x.deaths, 0))
                     for _, x in g.sort_values("year").iterrows()]
                 for m, g in s1[s1.target == tg].groupby("model")} for tg in s1.target.unique()}
D["sim_hist"] = {tg: {m: [dict(year=int(x.year), f=r(x.forecast), lo=r(x.lo), hi=r(x.hi), y=r(x.registered), v=x.verdict)
                          for _, x in g.sort_values("year").iterrows()]
                      for m, g in s2[s2.target == tg].groupby("model")} for tg in s2.target.unique()}

js = "window.KGZ=" + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";\n"
(OUT / "data.js").write_text(js, encoding="utf-8")
print(f"site/data.js written: {len(js) / 1024:.0f} KB, {len(D)} blocks")
