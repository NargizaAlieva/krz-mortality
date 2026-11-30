"""
Task 2 - Step 2: one- and three-year-ahead mortality prediction with time-based validation.

Task:   predict the age-standardised death rate (SDR) of year T from information available at the
        forecast origin t = T - h (horizon h = 1 or 3 years), for every country x sex series in the
        WHO European Region panel (51 countries, 2000-2022).
Target: models learn dy = log SDR(T) - log SDR(t); the level forecast is SDR(t) * exp(dy_hat).
        (Tree models cannot extrapolate levels outside the training range; growth rates can.)
Validation: expanding window. For each test year T in 2018..2022 the models are re-trained only on
        transitions that END at or before the origin t = T - h, then predict year T.
Feature sets: "full" (lags + other causes + socioeconomic/health-system predictors) and
        "lags" (own lags, sex, COVID flag only) - shows what the predictors add.

Models
  persistence     SDR(T) = SDR(T-1)                                   naive time-series baseline
  drift           SDR(T) = SDR(T-1) * exp(mean dy over last 5 years)  trend baseline
  linear          ordinary least squares on standardised features      "Linear Regression"
  random_forest   sklearn RandomForestRegressor
  xgboost         xgboost.XGBRegressor if installed, otherwise sklearn HistGradientBoostingRegressor
                  (the column `booster_impl` in the outputs says which one ran)

Usage: python scripts/05_models.py            (writes tables/T2_*.csv, data/clean/predictions_*.csv)
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN, TABLES = os.path.join(ROOT, "data", "clean"), os.path.join(ROOT, "tables")
SEED = 42
TEST_YEARS = [2018, 2019, 2020, 2021, 2022]
COVID_YEARS = {2020, 2021}
CENTRAL_ASIA = ["KGZ", "KAZ", "TJK", "TKM", "UZB"]

try:
    from xgboost import XGBRegressor
    BOOSTER = "xgboost"
except ImportError:                                   # pragma: no cover - environment dependent
    XGBRegressor = None
    BOOSTER = "sklearn-HistGradientBoosting"

PRED = ["pop65_pct", "gdp_pc_usd", "alcohol_l", "health_exp_gdp", "oop_pct", "beds_100k",
        "physicians_100k", "unemployment", "gini", "obesity_pct", "measles_vacc"]
STALE = ["health_exp_gdp_age", "beds_100k_age", "physicians_100k_age", "alcohol_l_age", "unemployment_age", "gini_age"]


def make_features(panel: pd.DataFrame, target: str, h: int = 1) -> pd.DataFrame:
    """One row per (country, sex, t): features known at t, label = dy for t -> t+h."""
    # complete the calendar grid so that shifts by k rows always mean k years (missing years -> NaN rows)
    keys = panel[["country", "sex"]].drop_duplicates()
    grid = keys.merge(pd.DataFrame({"year": range(panel.year.min(), panel.year.max() + 1)}), how="cross")
    d = grid.merge(panel, on=["country", "sex", "year"], how="left")
    d["country_name"] = d.groupby("country")["country_name"].transform("first")
    d = d.sort_values(["country", "sex", "year"]).reset_index(drop=True)
    g = d.groupby(["country", "sex"])
    for c in ("ihd", "cvd", "allc"):
        d[f"log_{c}"] = np.log(d[c].where(d[c] > 0))
    y = d[f"log_{target}"]
    d["lvl"] = y
    # Growth features are measured from the most recent NON-COVID reference year, so that the
    # 2020-2021 spike and the 2022 rebound are not mistaken for a trend (all values are known at t).
    # Lags are matched by calendar year, so a gap in a series gives NaN rather than a wrong lag.
    lvl = d.set_index(["country", "sex", "year"])[f"log_{target}"]

    def lag_growth(row_year, c, s, back):
        ref = row_year - back
        while ref in COVID_YEARS and ref < row_year:
            ref -= 1                                    # step back past COVID years
        v0 = lvl.get((c, s, ref), np.nan)
        return ref, v0

    for name, back in (("d1", 1), ("d3", 3)):
        refs = [lag_growth(yr, c, sx, back) for c, sx, yr in zip(d.country, d.sex, d.year)]
        span = d["year"].values - np.array([r[0] for r in refs])
        d[name] = (y.values - np.array([r[1] for r in refs])) / span
    # drift baseline: mean annual log change over the 5 years before the latest non-COVID year
    refs5 = [lag_growth(yr, c, sx, 5) for c, sx, yr in zip(d.country, d.sex, d.year)]
    span5 = d["year"].values - np.array([r[0] for r in refs5])
    d["drift"] = (y.values - np.array([r[1] for r in refs5])) / span5
    d["y_t"] = d[target]
    nxt = g[f"log_{target}"].shift(-h)
    ok = (g["year"].shift(-h) - d["year"]) == h
    d["dy"] = (nxt - y).where(ok)
    d["target_year"] = d["year"] + h
    d["y_next"] = np.exp(nxt).where(ok)
    d["male"] = (d["sex"] == "male").astype(int)
    d["female"] = (d["sex"] == "female").astype(int)
    d["covid_t"] = d["year"].isin(COVID_YEARS).astype(int)      # origin year is a COVID year (known at t)
    d["log_gdp"] = np.log(d["gdp_pc_usd"])
    return d[d["lvl"].notna()]


def feature_list(target, fs="full"):
    if fs == "lags":
        return ["lvl", "d1", "d3", "male", "female", "covid_t"]
    ctx = [f"log_{c}" for c in ("ihd", "cvd", "allc") if c != target]
    # The "<var>_age" staleness columns are deliberately NOT used: for series that stop in 2014 they grow
    # by one every year and act as a hidden calendar variable (it correlated with the post-COVID rebound).
    return ["lvl", "d1", "d3"] + ctx + ["male", "female", "covid_t", "log_gdp"] + \
           [p for p in PRED if p != "gdp_pc_usd"]


def models():
    m = {
        "linear": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LinearRegression()),
        "random_forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                       RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5,
                                                             n_jobs=-1, random_state=SEED)),
    }
    if XGBRegressor is not None:
        m["xgboost"] = XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                                    colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, random_state=SEED)
    else:
        m["xgboost"] = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.03, max_depth=4,
                                                     min_samples_leaf=20, l2_regularization=1.0, random_state=SEED)
    return m


def rolling_forecast(feat: pd.DataFrame, target: str, h: int = 1, fs: str = "full") -> pd.DataFrame:
    X_cols = feature_list(target, fs)
    lab = feat[feat["dy"].notna()]
    out = []
    for T in TEST_YEARS:
        tr = lab[lab["target_year"] <= T - h]          # only transitions completed by the origin
        te = lab[lab["target_year"] == T]
        if te.empty:
            continue
        # leakage guards: every training outcome is observed by the forecast origin T - h,
        # and every test feature row is dated at the origin
        assert tr["target_year"].max() <= T - h and tr["year"].max() <= T - 2 * h, "training data after origin"
        assert (te["year"] == T - h).all(), "test features not dated at the origin"
        base = te[["country", "country_name", "sex", "year", "target_year", "y_t", "y_next"]].copy()
        base["persistence"] = te["y_t"]
        base["drift"] = te["y_t"] * np.exp(h * te["drift"].fillna(0))
        for name, mdl in models().items():
            mdl.fit(tr[X_cols], tr["dy"])
            base[name] = te["y_t"] * np.exp(mdl.predict(te[X_cols]))
        base["n_train"] = len(tr)
        out.append(base)
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "target", target)
    res.insert(1, "horizon", h)
    res.insert(2, "features", fs)
    res["booster_impl"] = BOOSTER
    return res


def forecast_next(feat, target, h=1, country="KGZ", year=2022):
    """Fit on everything observed (transitions ending <= year) and forecast year+h."""
    X_cols = feature_list(target)
    lab = feat[feat["dy"].notna() & (feat["target_year"] <= year)]
    assert lab["target_year"].max() <= year, "training data after origin"
    q = feat[(feat["country"] == country) & (feat["year"] == year)]
    rows = q[["country", "sex", "year", "y_t"]].copy()
    rows["drift"] = q["y_t"] * np.exp(h * q["drift"].fillna(0))
    for name, mdl in models().items():
        mdl.fit(lab[X_cols], lab["dy"])
        rows[name] = q["y_t"] * np.exp(mdl.predict(q[X_cols]))
    rows.insert(0, "target", target)
    rows["forecast_year"] = year + h
    return rows


MODELS = ["persistence", "drift", "linear", "random_forest", "xgboost"]


def metrics(df: pd.DataFrame, subset: str) -> list:
    rows = []
    rmse_p = np.sqrt(((df["persistence"] - df["y_next"]) ** 2).mean())
    for m in MODELS:
        e = df[m] - df["y_next"]
        rmse = np.sqrt((e ** 2).mean())
        rows.append({"subset": subset, "model": m, "n": len(df), "MAE": e.abs().mean(), "RMSE": rmse,
                     "MAPE_pct": 100 * (e.abs() / df["y_next"]).mean(), "bias": e.mean(),
                     "skill_vs_persistence_pct": 100 * (1 - rmse / rmse_p)})
    return rows


def cluster_bootstrap_mae_diff(df, model, ref="persistence", n=2000, seed=SEED):
    """95% CI of MAE(model) - MAE(ref), resampling whole countries (errors within a country are correlated)."""
    rng = np.random.default_rng(seed)
    d = df.assign(diff=(df[model] - df["y_next"]).abs() - (df[ref] - df["y_next"]).abs())
    by = d.groupby("country")["diff"].agg(["sum", "count"])
    idx = np.arange(len(by))
    boots = []
    for _ in range(n):
        s = by.iloc[rng.choice(idx, len(idx), replace=True)]
        boots.append(s["sum"].sum() / s["count"].sum())
    return d["diff"].mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


SUBSETS = {
    "all countries, 2018-2022": lambda r: r,
    "all countries, pre-COVID test years 2018-2019": lambda r: r[r.target_year <= 2019],
    "all countries, COVID-affected test years 2020-2022": lambda r: r[r.target_year >= 2020],
    "Central Asia, 2018-2022": lambda r: r[r.country.isin(CENTRAL_ASIA)],
    "Central Asia, 2018-2019": lambda r: r[r.country.isin(CENTRAL_ASIA) & (r.target_year <= 2019)],
    "Kyrgyzstan, 2018-2022": lambda r: r[r.country == "KGZ"],
    "Kyrgyzstan, 2018-2019": lambda r: r[(r.country == "KGZ") & (r.target_year <= 2019)],
}

if __name__ == "__main__":
    panel = pd.read_csv(os.path.join(CLEAN, "panel_country_sex_year.csv"))
    all_res, all_fc, met, sig = [], [], [], []
    for target in ["ihd", "allc", "cvd"]:
        for h in (1, 3):
            feat = make_features(panel, target, h)
            all_fc.append(forecast_next(feat, target, h))
            for fs in ("full", "lags"):
                res = rolling_forecast(feat, target, h, fs)
                all_res.append(res)
                for name, f in SUBSETS.items():
                    for r in metrics(f(res), name):
                        met.append({"target": target, "horizon": h, "features": fs, **r})
                if fs != "full":
                    continue
                for m in ["drift", "linear", "random_forest", "xgboost"]:
                    for name in ["all countries, 2018-2022", "all countries, pre-COVID test years 2018-2019"]:
                        df = SUBSETS[name](res)
                        diff, lo, hi = cluster_bootstrap_mae_diff(df, m)
                        sig.append({"target": target, "horizon": h, "subset": name, "model": m,
                                    "mae_minus_persistence": diff, "ci95_lo": lo, "ci95_hi": hi,
                                    "significant_at_95": (hi < 0) or (lo > 0), "n": len(df),
                                    "n_countries": df.country.nunique()})
            print("done", target, h, flush=True)
    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(os.path.join(CLEAN, "predictions_rolling_2018_2022.csv"), index=False)
    pd.concat(all_fc, ignore_index=True).round(2).to_csv(os.path.join(TABLES, "T2_05_kgz_forecasts.csv"), index=False)
    met = pd.DataFrame(met)
    met["booster_impl"] = BOOSTER
    met.round(3).to_csv(os.path.join(TABLES, "T2_01_metrics.csv"), index=False)
    pd.DataFrame(sig).round(4).to_csv(os.path.join(TABLES, "T2_02_significance_vs_persistence.csv"), index=False)
    full = res[res.features == "full"]
    long = full.melt(id_vars=["target", "horizon", "country", "country_name", "sex", "target_year", "y_next"],
                     value_vars=MODELS, var_name="model", value_name="pred")
    long["abs_err"] = (long.pred - long.y_next).abs()
    (long.groupby(["target", "horizon", "model", "target_year"])["abs_err"].mean().unstack().round(2)
         .to_csv(os.path.join(TABLES, "T2_03_mae_by_year.csv")))
    (long[long.target_year <= 2019].groupby(["target", "horizon", "country_name", "model"])["abs_err"].mean()
         .unstack("model").round(2).to_csv(os.path.join(TABLES, "T2_04_mae_by_country_preCOVID.csv")))
    full[full.country == "KGZ"].round(2).to_csv(os.path.join(TABLES, "T2_06_kgz_predictions.csv"), index=False)
    print("booster:", BOOSTER)
    show = met[(met.features == "full") & met.subset.isin(["all countries, pre-COVID test years 2018-2019",
                                                         "all countries, COVID-affected test years 2020-2022"])]
    print(show.pivot_table(index=["target", "horizon", "subset"], columns="model", values="RMSE").round(1).to_string())
