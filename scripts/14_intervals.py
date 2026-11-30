"""Task 4 step 2: prediction intervals for the Task 2 mortality forecasts - baselines vs proposed method.

Proposed method (N-ACI: Normalised Adaptive Conformal Inference). Candidate components:
  1. normalised conformity score   s_i = |y_i - yhat_i| / u(x_i),  u(x) = half-width of the QRF (1-alpha)
     interval from the same forest - intervals widen where the forest itself is unsure (Lei et al. 2018 idea);
  2. time-weighted calibration      past out-of-sample scores weighted w_i = exp(-lambda * (T - year_i)),
     weighted conformal quantile with the test point at weight 1 (Barber et al. 2023, nonexchangeable CP);
  3. adaptive miscoverage           alpha_T = alpha + gamma * sum_{s <= T-h} (alpha - err_s): after years in
     which intervals missed too often, the next intervals widen (Gibbs & Candes 2021, ACI), using only
     outcomes already observed at the forecast origin (lag h).
Interval for year T:  yhat +/- Q_w(1 - alpha_T) * u(x)   on the dy = log-change scale.
Component 2 is kept as a tunable option: the 2010-2016 tuning selects lambda = 0 (no time weighting), so the
final method is normalised scores + adaptive alpha; the ablation reports what time weighting would change.

Baselines: Gaussian (OOB residual SD), quantile regression forest (Meinshausen 2006), gradient-boosting
quantile regression, split conformal (Vovk/Lei), conformalised quantile regression CQR (Romano et al. 2019).
Protocol: hyper-parameters (lambda, gamma) are chosen on 2010-2016 only (minimum mean interval score over all
targets and horizons); 2017-2022 is the untouched test period (contains the COVID shock 2020-2021).
Outputs: tables/T4_01..T4_10, figures/F26..F30
"""
import importlib.util
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN, TABLES, FIG = ROOT / "data/clean", ROOT / "tables", ROOT / "figures"
spec = importlib.util.spec_from_file_location("sa", ROOT / "scripts" / "10_spatial_analysis.py")
sa = importlib.util.module_from_spec(spec); spec.loader.exec_module(sa)
TUNE, TEST = range(2010, 2017), range(2017, 2023)
SEED = 42
GAMMAS, LAMBDAS = [0.0, 0.1, 0.25, 0.5, 1.0], [0.0, 0.1, 0.25, 0.5, 1.0]
QLEV = {0.20: (0.10, 0.90), 0.10: (0.05, 0.95), 0.05: (0.025, 0.975)}


# ------------------------------------------------------------------------------------------- conformal core
def wquantile(scores, weights, level):
    """Weighted conformal quantile with an extra point at +inf carrying weight 1 (the test point)."""
    if len(scores) == 0:
        return np.inf
    o = np.argsort(scores); s, w = scores[o], weights[o]
    cum = np.cumsum(w) / (w.sum() + 1.0)
    k = np.searchsorted(cum, level, side="left")
    return s[k] if k < len(s) else np.inf


def conformal(d, alpha, h, lam=0.0, gamma=0.0, score="abs", norm="qrf"):
    """Rolling conformal intervals for one (target, h) block. Returns lo, hi (dy scale) and alpha_T used."""
    ql, qh = QLEV[alpha]
    d = d.copy()
    if norm == "qrf":
        u = (d[f"qrf_{qh}"] - d[f"qrf_{ql}"]).clip(lower=1e-4).values / 2
    elif norm == "tree":
        u = d.tree_sd.clip(lower=1e-4).values
    else:
        u = np.ones(len(d))
    if score == "cqr":
        lo_q, hi_q = d[f"qrf_{ql}"].values, d[f"qrf_{qh}"].values
        sc = np.maximum(lo_q - d.y.values, d.y.values - hi_q)
    else:
        sc = np.abs(d.y.values - d.yhat.values) / u
    years = d.target_year.values
    lo, hi, a_used = np.full(len(d), np.nan), np.full(len(d), np.nan), np.full(len(d), np.nan)
    err = {}
    for T in sorted(set(years)):
        cal = years <= T - h
        if cal.sum() < 30:
            continue
        a_T = alpha + gamma * sum(alpha - e for s, e in err.items() if s <= T - h)
        a_T = float(np.clip(a_T, 0.005, 0.5))
        w = np.exp(-lam * (T - years[cal]))
        Q = wquantile(sc[cal], w, 1 - a_T)
        m = years == T
        if score == "cqr":
            lo[m], hi[m] = d[f"qrf_{ql}"].values[m] - Q, d[f"qrf_{qh}"].values[m] + Q
        else:
            lo[m], hi[m] = d.yhat.values[m] - Q * u[m], d.yhat.values[m] + Q * u[m]
        a_used[m] = a_T
        err[T] = np.mean((d.y.values[m] < lo[m]) | (d.y.values[m] > hi[m]))
    return lo, hi, a_used


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def aggregated_aci(d, alpha, h, eta=0.1, gammas=GAMMAS):
    """EXPLORATORY (post-hoc): exponentially weighted aggregation of N-ACI experts with different gamma,
    separately for lower and upper bounds, by past pinball loss (idea of AgACI, Zaffran et al. 2022).
    Added after seeing test results - reported as exploratory, not as the confirmatory method."""
    ex = [conformal(d, alpha, h, 0.0, g)[:2] for g in gammas]
    yrs = d.target_year.values
    lo, hi = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for T in sorted(set(yrs)):
        m = yrs == T
        past = (yrs <= T - h) & ~np.isnan(ex[0][0])
        if not past.any():
            lo[m], hi[m] = ex[0][0][m], ex[0][1][m]
            continue
        nyr = len(set(yrs[past]))
        Ll = np.array([pinball(d.y.values[past], e[0][past], alpha / 2).sum() / past.sum() * nyr for e in ex])
        Lh = np.array([pinball(d.y.values[past], e[1][past], 1 - alpha / 2).sum() / past.sum() * nyr for e in ex])
        wl = np.exp(-eta * (Ll - Ll.min())); wl /= wl.sum()
        wh = np.exp(-eta * (Lh - Lh.min())); wh /= wh.sum()
        lo[m] = sum(w * e[0][m] for w, e in zip(wl, ex)); hi[m] = sum(w * e[1][m] for w, e in zip(wh, ex))
    return lo, hi


def baselines(d, alpha):
    ql, qh = QLEV[alpha]
    z = stats.norm.ppf(1 - alpha / 2)
    out = {"Gaussian (OOB residual SD)": (d.yhat - z * d.oob_sd, d.yhat + z * d.oob_sd),
           "Quantile regression forest": (d[f"qrf_{ql}"], d[f"qrf_{qh}"])}
    g = np.sort(np.c_[d[f"gbm_{ql}"], d[f"gbm_{qh}"]], axis=1)      # repair quantile crossing
    out["Gradient-boosting quantile regression"] = (g[:, 0], g[:, 1])
    return {k: (np.asarray(v[0], float), np.asarray(v[1], float)) for k, v in out.items()}


def all_methods(d, alpha, h, lam, gamma):
    res = baselines(d, alpha)
    res["Split conformal"] = conformal(d, alpha, h, score="abs", norm="none")[:2]
    res["CQR (conformalised QRF)"] = conformal(d, alpha, h, score="cqr")[:2]
    res["Proposed: N-ACI"] = conformal(d, alpha, h, lam, gamma, "abs", "qrf")[:2]
    return res


ABLATIONS = {   # name: (lambda: None = tuned value, gamma: None = tuned value, score, norm)
    "Proposed: N-ACI": (None, None, "abs", "qrf"),
    "- without adaptive alpha (gamma=0)": (None, 0.0, "abs", "qrf"),
    "- without normalisation": (None, None, "abs", "none"),
    "- normalised by tree SD instead of QRF width": (None, None, "abs", "tree"),
    "- CQR score instead of normalised score": (None, None, "cqr", "qrf"),
    "+ time weighting (lambda=0.25)": (0.25, None, "abs", "qrf"),
    "+ time weighting (lambda=0.5)": (0.5, None, "abs", "qrf"),
    "- no normalisation, no adaptation (= split conformal)": (0.0, 0.0, "abs", "none"),
}


def metrics(y, lo, hi, alpha, yt=None):
    y, lo, hi = map(np.asarray, (y, lo, hi))
    miss_lo, miss_hi = y < lo, y > hi
    width = hi - lo
    iscore = width + 2 / alpha * ((lo - y) * miss_lo + (y - hi) * miss_hi)
    return dict(coverage=np.mean(~(miss_lo | miss_hi)), width=np.mean(width) * 100, interval_score=np.mean(iscore) * 100,
                n=len(y))


def frame(base, alpha, lam, gamma, methods_fn=all_methods):
    """Long table: one row per forecast x method with lo/hi on dy scale."""
    out = []
    for (tg, h), d in base.groupby(["target", "h"]):
        d = d.sort_values("target_year").reset_index(drop=True)
        for name, (lo, hi) in methods_fn(d, alpha, h, lam, gamma).items():
            o = d[["target", "h", "country", "sex", "target_year", "y", "yhat", "y_t", "y_next"]].copy()
            o["method"], o["lo"], o["hi"] = name, lo, hi
            out.append(o)
    f = pd.concat(out, ignore_index=True)
    f["miss"] = (f.y < f.lo) | (f.y > f.hi)
    f["width"] = (f.hi - f.lo) * 100
    f["iscore"] = (f.hi - f.lo + 2 / alpha * ((f.lo - f.y).clip(lower=0) + (f.y - f.hi).clip(lower=0))) * 100
    return f


def ablation_fn(lam, gamma):
    def fn(d, alpha, h, _l, _g):
        return {k: conformal(d, alpha, h, lam if a is None else a, gamma if b is None else b, sc, nm)[:2]
                for k, (a, b, sc, nm) in ABLATIONS.items()}
    return fn


def summarise(f, years):
    q = f[f.target_year.isin(years)]
    return q.groupby("method").agg(coverage=("miss", lambda m: 1 - m.mean()), width=("width", "mean"),
                                   interval_score=("iscore", "mean"), n=("miss", "size"))


def cluster_boot(f, a, b, years, rng, B=2000):
    """Country-cluster bootstrap CI for the mean interval-score difference a - b (paired forecasts)."""
    q = f[f.target_year.isin(years)]
    pa = q[q.method == a].set_index(["target", "h", "country", "sex", "target_year"]).iscore
    pb = q[q.method == b].set_index(["target", "h", "country", "sex", "target_year"]).iscore
    dlt = (pa - pb).dropna().reset_index()
    g = dlt.groupby("country").iscore.agg(["sum", "count"])
    sims = []
    for _ in range(B):
        s = g.iloc[rng.integers(0, len(g), len(g))]
        sims.append(s["sum"].sum() / s["count"].sum())
    return dlt.iscore.mean(), np.quantile(sims, 0.025), np.quantile(sims, 0.975)


def coverage_ci(f, method, years, rng, B=2000):
    q = f[(f.method == method) & f.target_year.isin(years)]
    g = q.groupby("country").miss.agg(["sum", "count"])
    sims = [1 - (s := g.iloc[rng.integers(0, len(g), len(g))])["sum"].sum() / s["count"].sum() for _ in range(B)]
    return np.quantile(sims, 0.025), np.quantile(sims, 0.975)


# ------------------------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    base = pd.read_csv(CLEAN / "interval_base_seed42.csv")
    base = base[base.target_year >= 2007]
    alpha = 0.10

    # ---- 1. tune lambda, gamma on 2010-2016 (all targets and horizons pooled)
    grid = []
    for lam in LAMBDAS:
        for gam in GAMMAS:
            f = frame(base, alpha, lam, gam, lambda d, a, h, l, g: {"p": conformal(d, a, h, l, g)[:2]})
            for per, yrs in (("tune 2010-2016", TUNE), ("test 2017-2022", TEST)):
                s = summarise(f, yrs).iloc[0]
                grid.append(dict(lam=lam, gamma=gam, period=per, coverage=s.coverage, width=s.width,
                                 interval_score=s.interval_score))
    grid = pd.DataFrame(grid)
    grid.round(4).to_csv(TABLES / "T4_01_tuning_grid.csv", index=False)
    tune = grid[grid.period.str.startswith("tune")]
    best = tune.loc[tune.interval_score.idxmin()]
    LAM, GAM = float(best.lam), float(best.gamma)
    print(f"chosen on 2010-2016: lambda={LAM}, gamma={GAM}  (IS {best.interval_score:.2f}, cov {best.coverage:.3f})")

    # ---- 2. main comparison
    t0 = time.perf_counter()
    f = frame(base, alpha, LAM, GAM)
    t_all = time.perf_counter() - t0
    f.to_csv(CLEAN / "interval_forecasts_alpha10.csv", index=False)
    rows = []
    for per, yrs in (("test 2017-2022", TEST), ("pre-COVID test 2017-2019", range(2017, 2020)),
                     ("COVID and rebound 2020-2022", range(2020, 2023)), ("back-test 2010-2016", TUNE)):
        s = summarise(f, yrs)
        for m, r in s.iterrows():
            lo_c, hi_c = coverage_ci(f, m, yrs, rng, B=1000)
            rows.append(dict(period=per, method=m, coverage=r.coverage, coverage_ci=f"[{lo_c:.3f}; {hi_c:.3f}]",
                             width_logpts=r.width, interval_score=r.interval_score, n=int(r.n)))
    main_tab = pd.DataFrame(rows)
    main_tab.round(4).to_csv(TABLES / "T4_02_main_comparison.csv", index=False)
    print(main_tab[main_tab.period.str.startswith("test")].round(3).to_string())

    # significance: proposed vs each baseline (test period, pooled + per period)
    sig = []
    P = "Proposed: N-ACI"
    for per, yrs in (("test 2017-2022", TEST), ("COVID and rebound 2020-2022", range(2020, 2023)),
                     ("pre-COVID test 2017-2019", range(2017, 2020))):
        for m in f.method.unique():
            if m == P:
                continue
            d_, lo_, hi_ = cluster_boot(f, P, m, yrs, rng)
            base_is = summarise(f, yrs).loc[m, "interval_score"]
            sig.append(dict(period=per, baseline=m, IS_difference=d_, ci_low=lo_, ci_high=hi_,
                            relative_change_pct=d_ / base_is * 100, significant=bool(hi_ < 0 or lo_ > 0)))
    sig = pd.DataFrame(sig)
    sig.round(3).to_csv(TABLES / "T4_03_significance.csv", index=False)
    print(sig.round(2).to_string())

    # per target x horizon (test period)
    per_t = (f[f.target_year.isin(TEST)].groupby(["target", "h", "method"])
             .agg(coverage=("miss", lambda m: 1 - m.mean()), width=("width", "mean"), interval_score=("iscore", "mean"))
             .reset_index())
    per_t.round(3).to_csv(TABLES / "T4_04_by_target_horizon.csv", index=False)

    # per year (for figure)
    by_year = (f.groupby(["method", "target_year"]).agg(coverage=("miss", lambda m: 1 - m.mean()),
                                                         width=("width", "mean"), interval_score=("iscore", "mean"))
               .reset_index())
    by_year.round(4).to_csv(TABLES / "T4_05_by_year.csv", index=False)

    # conditional coverage: by sex, region (Central Asia), share of countries badly under-covered
    ca = {"KGZ", "KAZ", "TJK", "TKM", "UZB"}
    q = f[f.target_year.isin(TEST)].copy()
    q["group"] = np.where(q.country.isin(ca), "Central Asia", "rest of WHO Europe")
    cond = []
    for m, g in q.groupby("method"):
        cc = 1 - g.groupby("country").miss.mean()
        r = dict(method=m, worst_country_coverage=cc.min(), share_countries_below_70pct=(cc < 0.7).mean(),
                 coverage_std_across_countries=cc.std())
        for s_, gg in g.groupby("sex"):
            r[f"coverage_{s_}"] = 1 - gg.miss.mean()
        for s_, gg in g.groupby("group"):
            r[f"coverage_{s_}"] = 1 - gg.miss.mean()
        cond.append(r)
    pd.DataFrame(cond).round(3).to_csv(TABLES / "T4_06_conditional_coverage.csv", index=False)

    # ---- 3. ablation
    fa = frame(base, alpha, LAM, GAM, ablation_fn(LAM, GAM))
    ab = []
    for per, yrs in (("test 2017-2022", TEST), ("COVID and rebound 2020-2022", range(2020, 2023)),
                     ("pre-COVID test 2017-2019", range(2017, 2020))):
        s = summarise(fa, yrs)
        for m, r in s.iterrows():
            d_, lo_, hi_ = (0, 0, 0) if m == P else cluster_boot(fa, P, m, yrs, rng, B=1000)
            ab.append(dict(period=per, variant=m, coverage=r.coverage, width=r.width, interval_score=r.interval_score,
                           proposed_minus_variant=d_, ci=f"[{lo_:.2f}; {hi_:.2f}]", significant=bool(hi_ < 0 or lo_ > 0)))
    pd.DataFrame(ab).round(4).to_csv(TABLES / "T4_07_ablation.csv", index=False)
    print(pd.DataFrame(ab).round(3).to_string())

    # ---- 4. robustness: alpha levels
    rob = []
    for a in (0.20, 0.05):
        fr = frame(base, a, LAM, GAM)
        for per, yrs in (("test 2017-2022", TEST), ("back-test 2010-2016", TUNE)):
            s = summarise(fr, yrs)
            for m, r in s.iterrows():
                rob.append(dict(nominal=1 - a, period=per, method=m, coverage=r.coverage, width=r.width,
                                interval_score=r.interval_score))
    pd.DataFrame(rob).round(4).to_csv(TABLES / "T4_08_robustness_alpha.csv", index=False)

    # ---- 5. computational cost of the interval step (base-model cost is in T4_00)
    rt = pd.read_csv(TABLES / "T4_00_runtime_seed42.csv")
    tm = {}
    d = base[(base.target == "ihd") & (base.h == 3)].sort_values("target_year").reset_index(drop=True)
    for name, fn in [("Split conformal", lambda: conformal(d, alpha, 3, score="abs", norm="none")),
                     ("CQR", lambda: conformal(d, alpha, 3, score="cqr")),
                     ("Proposed: N-ACI", lambda: conformal(d, alpha, 3, LAM, GAM))]:
        t0 = time.perf_counter()
        for _ in range(20):
            fn()
        tm[name] = (time.perf_counter() - t0) / 20 / d.target_year.nunique() * 1000
    eff = pd.DataFrame([
        dict(method="Gaussian (OOB residual SD)", needs="RF fit + OOB", seconds_per_fold=rt.rf_fit_s.mean()),
        dict(method="Quantile regression forest", needs="RF fit + leaf weights", seconds_per_fold=rt.rf_fit_s.mean() + rt.qrf_s.mean()),
        dict(method="Gradient-boosting quantile regression", needs="2 extra boosted models per alpha",
             seconds_per_fold=rt.gbm_6quantiles_s.mean() / 3),
        dict(method="Split conformal", needs="RF fit + stored residuals", seconds_per_fold=rt.rf_fit_s.mean() + tm["Split conformal"] / 1000),
        dict(method="CQR (conformalised QRF)", needs="QRF + stored scores", seconds_per_fold=rt.rf_fit_s.mean() + rt.qrf_s.mean() + tm["CQR"] / 1000),
        dict(method="Proposed: N-ACI", needs="QRF + stored scores + 1 scalar update",
             seconds_per_fold=rt.rf_fit_s.mean() + rt.qrf_s.mean() + tm["Proposed: N-ACI"] / 1000)])
    eff["interval_step_ms_per_fold"] = eff.method.map({"Split conformal": tm["Split conformal"], "CQR (conformalised QRF)": tm["CQR"],
                                                       "Proposed: N-ACI": tm["Proposed: N-ACI"]})
    qrf_mb = (rt.n_test * rt.n_train * 8).max() / 2 ** 20        # dense test x train leaf-weight matrix
    eff["extra_memory_MB"] = eff.method.map({"Quantile regression forest": qrf_mb, "CQR (conformalised QRF)": qrf_mb,
                                             "Proposed: N-ACI": qrf_mb})
    eff["stored_calibration_scores"] = eff.method.map({"Split conformal": "all past OOS residuals",
                                                       "CQR (conformalised QRF)": "all past OOS scores",
                                                       "Proposed: N-ACI": "all past OOS scores + alpha_T"})
    eff.round(4).to_csv(TABLES / "T4_09_efficiency.csv", index=False)
    print(eff.round(3).to_string()); print(f"all interval methods for all folds: {t_all:.1f}s")

    # ---- 6. seed robustness (if extra base runs exist)
    seeds = []
    for sd in (42, 7, 123):
        fp = CLEAN / f"interval_base_seed{sd}.csv"
        if not fp.exists():
            continue
        b = pd.read_csv(fp); b = b[b.target_year >= 2007]
        fs = frame(b, alpha, LAM, GAM)
        for per, yrs in (("test 2017-2022", TEST), ("COVID and rebound 2020-2022", range(2020, 2023))):
            sm = summarise(fs, yrs)
            for m, r in sm.iterrows():
                seeds.append(dict(seed=sd, period=per, method=m, coverage=r.coverage, width=r.width,
                                  interval_score=r.interval_score))
    seeds = pd.DataFrame(seeds)
    seeds.round(4).to_csv(TABLES / "T4_10_seed_robustness.csv", index=False)

    # ---- 6b. exploratory: aggregation over gamma (post-hoc, see docstring)
    ex_rows = []
    for eta in (0.1, 1.0, 10.0, 100.0):
        fe = frame(base, alpha, LAM, GAM, lambda d, a, h, l, g: {"N-ACI (tuned)": conformal(d, a, h, l, g)[:2],
                                                                 "Aggregated ACI": aggregated_aci(d, a, h, eta)})
        for per, yrs in (("tune 2010-2016", TUNE), ("test 2017-2022", TEST), ("COVID and rebound 2020-2022", range(2020, 2023))):
            for m, r in summarise(fe, yrs).iterrows():
                if m == "N-ACI (tuned)" and eta != 0.1:
                    continue
                ex_rows.append(dict(method=m, eta=eta if m != "N-ACI (tuned)" else None, period=per, coverage=r.coverage,
                                    width=r.width, interval_score=r.interval_score))
    pd.DataFrame(ex_rows).round(4).to_csv(TABLES / "T4_12_exploratory_aggregated_aci.csv", index=False)

    # ---- 7. Kyrgyzstan: intervals for the next years (origin 2022), IHD both sexes
    kgz = kgz_forecast(base, alpha, LAM, GAM)
    kgz.round(2).to_csv(TABLES / "T4_11_kgz_forecast_intervals.csv", index=False)
    print(kgz.round(1).to_string())

    figures(f, fa, grid, LAM, GAM, kgz, alpha)


def kgz_forecast(base, alpha, lam, gamma):
    """Refit forest + QRF on all transitions ending <= 2022 and issue 90% intervals for origin 2022."""
    spec2 = importlib.util.spec_from_file_location("b13", ROOT / "scripts" / "13_interval_base.py")
    B = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(B)
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    panel = pd.read_csv(CLEAN / "panel_country_sex_year.csv")
    ql, qh = QLEV[alpha]
    out = []
    for h in (1, 3):
        feat = B.M.make_features(panel, "ihd", h); X = B.M.feature_list("ihd", "full")
        tr = feat[feat.dy.notna() & (feat.target_year <= 2022)]
        te = feat[(feat.year == 2022) & (feat.country == "KGZ") & (feat.sex == "both")]
        imp = SimpleImputer(strategy="median", add_indicator=True).fit(tr[X])
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1,
                                   random_state=SEED).fit(imp.transform(tr[X]), tr.dy.values)
        Xte = imp.transform(te[X]); yhat = rf.predict(Xte)[0]
        q = B.qrf_quantiles(rf, imp.transform(tr[X]), tr.dy.values, Xte, [ql, qh])
        u = max((q[qh][0] - q[ql][0]) / 2, 1e-4)
        d = base[(base.target == "ihd") & (base.h == h)].sort_values("target_year").reset_index(drop=True)
        lo, hi, a_used = conformal(d, alpha, h, lam, gamma)          # replay ACI history up to 2022
        err = {}
        for T in sorted(d.target_year.unique()):
            m = (d.target_year == T).values
            if np.isnan(lo[m]).all():
                continue
            err[T] = np.mean((d.y.values[m] < lo[m]) | (d.y.values[m] > hi[m]))
        a_T = float(np.clip(alpha + gamma * sum(alpha - e for s_, e in err.items() if s_ <= 2022), 0.005, 0.5))
        sc = np.abs(d.y - d.yhat).values / ((d[f"qrf_{qh}"] - d[f"qrf_{ql}"]).clip(lower=1e-4).values / 2)
        w = np.exp(-lam * (2022 + h - d.target_year.values))
        Q = wquantile(sc, w, 1 - a_T)
        y0 = te.y_t.values[0]
        out.append(dict(horizon=h, forecast_year=2022 + h, sdr_2022=y0, point=y0 * np.exp(yhat),
                        nact_lo=y0 * np.exp(yhat - Q * u), nact_hi=y0 * np.exp(yhat + Q * u),
                        qrf_lo=y0 * np.exp(q[ql][0]), qrf_hi=y0 * np.exp(q[qh][0]), alpha_used=a_T))
    return pd.DataFrame(out)


def figures(f, fa, grid, LAM, GAM, kgz, alpha):
    P = "Proposed: N-ACI"
    COL = {P: "#2a78d6", "CQR (conformalised QRF)": "#1baf7a", "Quantile regression forest": "#eda100",
           "Split conformal": "#e87ba4", "Gradient-boosting quantile regression": "#6250d6",
           "Gaussian (OOB residual SD)": "#9e9d98"}
    ORDER = list(COL)
    # F26 coverage and interval score by year
    by = (f[f.target_year >= 2010].groupby(["method", "target_year"])
          .agg(cov=("miss", lambda m: 1 - m.mean()), isc=("iscore", "mean")).reset_index())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for m in ORDER[::-1]:
        q = by[by.method == m]
        lw, z = (2.6, 5) if m == P else (1.4, 2)
        axes[0].plot(q.target_year, q["cov"], color=COL[m], lw=lw, zorder=z, marker="o", ms=3.5, label=m)
        axes[1].plot(q.target_year, q.isc, color=COL[m], lw=lw, zorder=z, marker="o", ms=3.5)
    axes[0].axhline(1 - alpha, color=sa.INK, lw=0.9, ls=(0, (4, 3)))
    axes[0].text(2010.1, 1 - alpha + 0.012, "nominal 90%", fontsize=7.5, color=sa.INK)
    for ax in axes:
        ax.axvspan(2016.5, 2022.5, color=sa.GRID, alpha=0.45, lw=0)
        ax.axvspan(2019.5, 2021.5, color="#f3b3b2", alpha=0.35, lw=0)
        ax.grid(axis="y", color=sa.GRID, lw=0.6); ax.set_xticks(range(2010, 2023, 2))
    axes[0].text(2016.6, 0.32, "test period", fontsize=7.5, color=sa.INK2); axes[0].text(2019.6, 0.32, "COVID", fontsize=7.5, color="#a32b2b")
    axes[0].set_ylabel("Empirical coverage"); axes[0].set_ylim(0.3, 1.0)
    axes[1].set_ylabel("Mean interval score (lower = better)")
    axes[0].set_title("Coverage of 90% intervals"); axes[1].set_title("Interval score")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.1))
    sa.finish(fig, "F26_interval_coverage_by_year", src="51 countries x 3 sexes x 3 targets x 2 horizons; expanding-window out-of-sample intervals. Tuning 2010-2016, test 2017-2022.", y=-0.06)

    # F27 coverage vs width, three periods
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, (ttl, yrs) in zip(axes, [("Test 2017-2022", TEST), ("Pre-COVID 2017-2019", range(2017, 2020)),
                                      ("COVID and rebound 2020-2022", range(2020, 2023))]):
        sm = summarise(f, yrs)
        for m in ORDER:
            r = sm.loc[m]
            ax.scatter(r.coverage, r.width, s=130 if m == P else 70, color=COL[m], edgecolor=sa.INK if m == P else "white", lw=1, zorder=3)
        ax.axvline(1 - alpha, color=sa.INK, lw=0.9, ls=(0, (4, 3)))
        ax.set_title(ttl, fontsize=9.5); ax.set_xlabel("Coverage"); ax.grid(color=sa.GRID, lw=0.6)
        ax.set_xlim(0.5, 1.0)
    axes[0].set_ylabel("Mean width, log points x 100")
    fig.legend(handles=[plt.Line2D([], [], marker="o", lw=0, color=COL[m], ms=8, label=m) for m in ORDER],
               loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.12))
    sa.finish(fig, "F27_coverage_vs_width", src="Ideal: on the dashed line (90%) and as low as possible. Same forecasts as F26.", y=-0.06)

    # F28 ablation
    ab = pd.read_csv(TABLES / "T4_07_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, per in zip(axes, ["test 2017-2022", "COVID and rebound 2020-2022"]):
        q = ab[(ab.period == per) & (ab.variant != P)].iloc[::-1]
        ci = q.ci.str.strip("[]").str.split(";", expand=True).astype(float)
        dd = -q.proposed_minus_variant.values                      # variant minus proposed
        ax.barh(q.variant, dd, color=np.where(dd > 0, "#e34948", "#2a78d6"), height=0.6)
        ax.errorbar(dd, range(len(q)), xerr=[dd - (-ci[1].values), (-ci[0].values) - dd], fmt="none", ecolor=sa.INK, lw=0.9, capsize=3)
        ax.axvline(0, color=sa.INK, lw=0.8); ax.grid(axis="x", color=sa.GRID, lw=0.6)
        ax.set_title(per, fontsize=9.5); ax.set_xlabel("Interval score of variant minus N-ACI\n(> 0: variant is worse)")
    sa.finish(fig, "F28_ablation", src="Bars: mean difference; whiskers: 95% country-cluster bootstrap CI.", y=-0.1)

    # F29 sensitivity heatmap (test period) with the tuned choice marked
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, per in zip(axes, ["tune 2010-2016", "test 2017-2022"]):
        g = grid[grid.period == per].pivot(index="lam", columns="gamma", values="interval_score")
        v = g.replace(np.inf, np.nan)
        im = ax.imshow(v.values, cmap=plt.get_cmap("Blues_r"), aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                val = g.values[i, j]
                ax.text(j, i, "inf" if not np.isfinite(val) else f"{val:.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if np.isfinite(val) and val < np.nanmedian(v.values) else sa.INK)
        ax.set_xticks(range(len(g.columns))); ax.set_xticklabels(g.columns); ax.set_yticks(range(len(g.index))); ax.set_yticklabels(g.index)
        ax.set_xlabel("gamma (ACI step)"); ax.set_ylabel("lambda (time decay)")
        bi, bj = list(g.index).index(LAM), list(g.columns).index(GAM)
        ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec="#e34948", lw=2))
        ax.set_title(f"Mean interval score, {per}", fontsize=9.5); ax.grid(False)
    sa.finish(fig, "F29_hyperparameter_sensitivity", src="Red box: setting chosen on 2010-2016 only. 'inf' = weighted calibration set too small, unbounded interval.", y=-0.06)

    # F30 Kyrgyzstan fan chart, IHD both sexes, h = 1
    q = f[(f.country == "KGZ") & (f.sex == "both") & (f.target == "ihd") & (f.h == 1) & (f.target_year >= 2010)]
    obs = q[q.method == P].sort_values("target_year")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(obs.target_year, obs.y_next, color=sa.INK, lw=2.2, marker="o", ms=4, label="Observed SDR", zorder=5)
    for m, off, col in [("Quantile regression forest", -0.12, COL["Quantile regression forest"]), (P, 0.12, COL[P])]:
        r = q[q.method == m].sort_values("target_year")
        lo, hi = r.y_t * np.exp(r.lo), r.y_t * np.exp(r.hi)
        ax.vlines(r.target_year + off, lo, hi, color=col, lw=3.2, alpha=0.85, label=f"{m}: 90% interval, 1 year ahead")
    k1 = kgz[kgz.horizon == 1].iloc[0]; k3 = kgz[kgz.horizon == 3].iloc[0]
    for k, x in ((k1, 2023), (k3, 2025)):
        ax.vlines(x + 0.12, k.nact_lo, k.nact_hi, color=COL[P], lw=3.2)
        ax.vlines(x - 0.12, k.qrf_lo, k.qrf_hi, color=COL["Quantile regression forest"], lw=3.2)
        ax.plot(x, k.point, marker="D", color=sa.INK, ms=5)
    ax.axvline(2022.5, color=sa.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(2022.6, ax.get_ylim()[1] * 0.98, "forecast", fontsize=7.5, va="top", color=sa.INK2)
    ax.set_xticks(list(range(2010, 2023, 2)) + [2023, 2025]); ax.grid(axis="y", color=sa.GRID, lw=0.6)
    ax.set_ylabel("IHD SDR per 100 000"); ax.legend(fontsize=7.3, loc="lower left")
    ax.set_title("Kyrgyzstan, ischaemic heart disease, both sexes: 90% prediction intervals")
    sa.finish(fig, "F30_kgz_ihd_intervals", src="2023 = 1-year-ahead and 2025 = 3-year-ahead forecasts from origin 2022 (diamond = random-forest point forecast).", y=-0.06)


if __name__ == "__main__":
    main()
