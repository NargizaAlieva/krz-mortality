"""Task 3 step 3: spatial regression (OLS vs spatial lag vs spatial error, maximum likelihood) and a
spatial vs non-spatial forecasting comparison on the rayon panel.

A. Cross-section (41 units). y = mean SDR 2016-2019 (main) and 2022-2023 (robustness).
   X = crude birth rate, infant mortality, log population density, distance to Bishkek (all standardised).
   OLS + Lagrange-multiplier tests; SAR  y = rho W y + X b + e;  SEM  y = X b + u, u = lambda W u + e.
B. Forecasting. Next-year log SDR change, expanding window, test years 2019, 2022-2025
   (2024-2025: only the 32 rayons whose territory did not change). Non-spatial features vs the same
   plus neighbours' averages (W x). Persistence / linear / random forest; bootstrap over rayons.
Outputs: tables/T3_06..T3_09, data/clean/district_forecasts.csv, figures/F23
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN, TABLES, FIG = ROOT / "data/clean", ROOT / "tables", ROOT / "figures"
spec = importlib.util.spec_from_file_location("sa", ROOT / "scripts" / "10_spatial_analysis.py")
sa = importlib.util.module_from_spec(spec); spec.loader.exec_module(sa)
SEED = 42
XVARS = ["cbr", "imr", "log_density", "dist_bishkek_km"]


# ================================================================ A. spatial regression by maximum likelihood
def ols(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n, k = X.shape
    s2 = e @ e / n
    ll = -n / 2 * (np.log(2 * np.pi * s2) + 1)
    cov = np.linalg.inv(X.T @ X) * (e @ e / (n - k))
    return dict(b=b, se=np.sqrt(np.diag(cov)), e=e, s2=s2, ll=ll, k=k + 1)


def lm_tests(y, X, W, fit):
    """Anselin (1988) LM-error and LM-lag tests and their robust versions."""
    n = len(y); e, s2 = fit["e"], fit["s2"]
    T = np.trace(W.T @ W + W @ W)
    M = np.eye(n) - X @ np.linalg.pinv(X)
    WXb = W @ X @ fit["b"]
    D = (WXb @ M @ WXb) / s2 + T
    de, dl = e @ W @ e / s2, e @ W @ y / s2
    out = {"LM_error": de ** 2 / T, "LM_lag": dl ** 2 / D,
           "robust_LM_error": (de - T / D * dl) ** 2 / (T * (1 - T / D)), "robust_LM_lag": (dl - de) ** 2 / (D - T)}
    return {k: (v, stats.chi2.sf(v, 1)) for k, v in out.items()}


def ml_spatial(y, X, W, kind):
    """Concentrated ML for SAR ('lag') or SEM ('error'); returns estimates with numerical-Hessian SEs."""
    n = len(y); eig = np.real(np.linalg.eigvals(W)); I = np.eye(n)
    lo, hi = 1 / eig.min() + 1e-6, 1 - 1e-6

    def resid(p):
        A = I - p * W
        if kind == "lag":
            ys, Xs = A @ y, X
        else:
            ys, Xs = A @ y, A @ X
        b, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
        return b, ys - Xs @ b

    def negll_conc(p):
        b, e = resid(p)
        s2 = e @ e / n
        return -(np.sum(np.log(1 - p * eig)) - n / 2 * np.log(2 * np.pi * s2) - n / 2)

    p = optimize.minimize_scalar(negll_conc, bounds=(lo, hi), method="bounded").x
    b, e = resid(p); s2 = e @ e / n

    def negll_full(theta):
        bb, pp, ls2 = theta[:-2], theta[-2], theta[-1]
        A = I - pp * W
        r = (A @ y - X @ bb) if kind == "lag" else (A @ (y - X @ bb))
        return -(np.sum(np.log(1 - pp * eig)) - n / 2 * np.log(2 * np.pi) - n / 2 * ls2 - r @ r / (2 * np.exp(ls2)))

    theta = np.r_[b, p, np.log(s2)]
    H = numerical_hessian(negll_full, theta)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = -negll_full(theta)
    # residuals for diagnostics: e (spatially filtered) is i.i.d. under the model
    return dict(b=b, se=se[:-2], rho=p, rho_se=se[-2], s2=s2, ll=ll, k=X.shape[1] + 2, e=e)


def numerical_hessian(f, x, h=1e-4):
    k = len(x); H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            xpp, xpm, xmp, xmm = (x.copy() for _ in range(4))
            hi, hj = h * max(1, abs(x[i])), h * max(1, abs(x[j]))
            xpp[i] += hi; xpp[j] += hj; xpm[i] += hi; xpm[j] -= hj
            xmp[i] -= hi; xmp[j] += hj; xmm[i] -= hi; xmm[j] -= hj
            H[i, j] = H[j, i] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * hi * hj)
    return H


def regression_block(cs, W, rng, label):
    y = cs["y"].values
    Z = (cs[XVARS] - cs[XVARS].mean()) / cs[XVARS].std()
    X = np.column_stack([np.ones(len(y)), Z.values])
    names = ["const"] + XVARS
    rows, diag = [], []
    o = ols(y, X)
    lm = lm_tests(y, X, W, o)
    fits = {"OLS": o, "Spatial lag (SAR)": ml_spatial(y, X, W, "lag"), "Spatial error (SEM)": ml_spatial(y, X, W, "error")}
    for m, f in fits.items():
        for nm, b, se in zip(names, f["b"], f["se"]):
            rows.append(dict(sample=label, model=m, term=nm, estimate=b, se=se, p=2 * stats.norm.sf(abs(b / se))))
        if "rho" in f:
            rows.append(dict(sample=label, model=m, term="rho" if "lag" in m else "lambda", estimate=f["rho"],
                             se=f["rho_se"], p=2 * stats.norm.sf(abs(f["rho"] / f["rho_se"]))))
        mt = sa.moran_test(f["e"], W, rng, nperm=4999)
        diag.append(dict(sample=label, model=m, log_lik=f["ll"], n_params=f["k"], AIC=2 * f["k"] - 2 * f["ll"],
                         residual_moran_I=mt["I"], residual_moran_p=mt["p_perm"],
                         pseudo_R2=1 - f["s2"] / y.var()))
    lmd = pd.DataFrame([dict(sample=label, test=k, statistic=v[0], p=v[1]) for k, v in lm.items()])
    return pd.DataFrame(rows), pd.DataFrame(diag), lmd


def loo_cross_section(cs, W, label):
    """Leave-one-rayon-out prediction of the period SDR: covariates only vs covariates + neighbours' SDR.
    Neighbour values are observed values of the other rayons (W has a zero diagonal), so no leakage of y_i."""
    y = cs["y"].values; n = len(y)
    X = cs[XVARS].values
    WX = W @ X
    B = (W > 0).astype(float)

    def nb_mean(i):
        """Neighbours' mean SDR for every unit with unit i removed from all neighbourhoods
        (so the held-out value never enters a training feature)."""
        Bi = B.copy(); Bi[:, i] = 0
        deg = Bi.sum(1)
        out = np.where(deg > 0, (Bi @ y) / np.where(deg > 0, deg, 1), np.nan)
        return np.where(np.isnan(out), np.nanmean(np.delete(y, i)), out)
    sets = {"Mean of other rayons": None,
            "Neighbours' mean only": lambda wy: wy[:, None],
            "OLS, covariates": lambda wy: X, "OLS, covariates + neighbours' SDR": lambda wy: np.column_stack([X, wy]),
            "RF, covariates": lambda wy: X,
            "RF, covariates + neighbours' SDR and covariates": lambda wy: np.column_stack([X, wy, WX])}
    rows = []
    for name, Ff in sets.items():
        pred = np.empty(n)
        for i in range(n):
            tr = np.arange(n) != i
            F = None if Ff is None else Ff(nb_mean(i))
            if F is None:
                pred[i] = y[tr].mean()
            elif name.startswith("RF"):
                m = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.6, random_state=SEED, n_jobs=-1)
                pred[i] = m.fit(F[tr], y[tr]).predict(F[i:i + 1])[0]
            else:
                m = LinearRegression().fit(F[tr], y[tr]); pred[i] = m.predict(F[i:i + 1])[0]
        e = pred - y
        rows.append(dict(sample=label, model=name, LOO_MAE=np.abs(e).mean(), LOO_RMSE=np.sqrt((e ** 2).mean()),
                         LOO_R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), abs_err=np.abs(e)))
    return rows


# ================================================================ B. spatial vs non-spatial forecasting
def make_panel(panel, units, W, T):
    lp = panel.pivot(index="territory", columns="year", values="sdr").loc[T].pipe(np.log)
    feats = []
    covs = {c: panel.pivot(index="territory", columns="year", values=c).loc[T] for c in ["cbr", "imr"]}
    ldens = np.log(units.set_index("territory").loc[T, "density_per_km2"].values)
    for t in range(2017, 2025):                       # origin year t, target t+1
        d1 = lp[t] - lp[t - 1]
        f = pd.DataFrame({"territory": T, "year": t, "target_year": t + 1,
                          "log_sdr": lp[t].values, "growth_1y": d1.values,
                          "cbr": covs["cbr"][t].values, "imr": covs["imr"][t].values, "log_density": ldens,
                          "covid_origin": int(t in (2020, 2021)),
                          "W_log_sdr": W @ lp[t].values, "W_growth_1y": W @ d1.values,
                          "W_cbr": W @ covs["cbr"][t].values, "W_imr": W @ covs["imr"][t].values,
                          "y": (lp[t + 1] - lp[t]).values, "sdr_t": np.exp(lp[t].values),
                          "sdr_next": np.exp(lp[t + 1].values)})
        f["own_minus_W"] = f.log_sdr - f.W_log_sdr
        feats.append(f)
    return pd.concat(feats, ignore_index=True)


NONSP = ["log_sdr", "growth_1y", "cbr", "imr", "log_density", "covid_origin"]
SPAT = NONSP + ["W_log_sdr", "W_growth_1y", "W_cbr", "W_imr", "own_minus_W"]


def forecast(df, changed):
    out = []
    for T_ in [2019, 2022, 2023, 2024, 2025]:
        tr = df[df.target_year <= T_ - 1]
        te = df[df.target_year == T_]
        if T_ >= 2024:      # rayons re-bounded in 2024: their 2024-2025 SDR refer to another territory
            te = te[~te.territory.isin(changed)]
            tr = tr[~((tr.target_year >= 2024) & tr.territory.isin(changed))]
        res = te[["territory", "target_year", "sdr_t", "sdr_next"]].copy()
        res["persistence"] = te.sdr_t
        for fs_name, fs in [("nonspatial", NONSP), ("spatial", SPAT)]:
            lr = make_pipeline(StandardScaler(), LinearRegression()).fit(tr[fs], tr.y)
            rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5, random_state=SEED,
                                       n_jobs=-1).fit(tr[fs], tr.y)
            res[f"linear_{fs_name}"] = te.sdr_t * np.exp(lr.predict(te[fs]))
            res[f"rf_{fs_name}"] = te.sdr_t * np.exp(rf.predict(te[fs]))
        out.append(res)
    return pd.concat(out, ignore_index=True)


def cluster_boot(err_a, err_b, groups, rng, B=2000):
    g = pd.DataFrame({"g": groups, "d": err_a - err_b}).groupby("g").d.agg(["sum", "count"])
    ids = np.arange(len(g))
    sims = []
    for _ in range(B):
        s = g.iloc[rng.choice(ids, len(ids))]
        sims.append(s["sum"].sum() / s["count"].sum())
    return (err_a - err_b).mean(), np.quantile(sims, 0.025), np.quantile(sims, 0.975)


def main():
    panel = pd.read_csv(CLEAN / "district_panel.csv")
    units = pd.read_csv(CLEAN / "district_units.csv").sort_values("territory").reset_index(drop=True)
    nb = pd.read_csv(CLEAN / "district_neighbours.csv")
    T = list(units.territory); W = sa.weights(T, nb)
    rng = np.random.default_rng(SEED)

    # ---------- A
    coefs, diags, lms, loo_rows = [], [], [], []
    for label, yrs in [("SDR 2016-2019", range(2016, 2020)), ("SDR 2022-2023", range(2022, 2024))]:
        cs = panel[panel.year.isin(yrs)].groupby("territory")[["sdr", "cbr", "imr"]].mean().loc[T]
        cs["y"] = cs.sdr
        cs["log_density"] = np.log(units.set_index("territory").loc[T, "density_per_km2"].values)
        cs["dist_bishkek_km"] = units.set_index("territory").loc[T, "dist_bishkek_km"].values
        c, d, l = regression_block(cs, W, rng, label)
        coefs.append(c); diags.append(d); lms.append(l)
        loo_rows += loo_cross_section(cs, W, label)
        if label == "SDR 2016-2019":            # sensitivity: drop Tokmok (a city among rural rayons)
            T2 = [t for t in T if t != "г. Токмок"]
            W2 = sa.weights(T2, nb[(nb.a != "г. Токмок") & (nb.b != "г. Токмок")])
            c, d, l = regression_block(cs.loc[T2], W2, rng, label + " without Tokmok")
            coefs.append(c); diags.append(d); lms.append(l)
    coefs, diags, lms = pd.concat(coefs), pd.concat(diags), pd.concat(lms)
    coefs.round(4).to_csv(TABLES / "T3_06_spatial_regression_coefficients.csv", index=False)
    diags.round(4).to_csv(TABLES / "T3_07_spatial_regression_fit.csv", index=False)
    lms.round(4).to_csv(TABLES / "T3_08_lm_tests.csv", index=False)
    print(diags.round(3).to_string()); print(lms.round(3).to_string())
    print(coefs[coefs["sample"] == "SDR 2016-2019"].round(3).to_string())
    loo = pd.DataFrame(loo_rows)
    # paired bootstrap over rayons: spatial minus non-spatial absolute error
    for lab_ in loo["sample"].unique():
        for a, b in [("OLS, covariates + neighbours' SDR", "OLS, covariates"),
                     ("RF, covariates + neighbours' SDR and covariates", "RF, covariates")]:
            ea = loo[(loo["sample"] == lab_) & (loo.model == a)].abs_err.iloc[0]
            eb = loo[(loo["sample"] == lab_) & (loo.model == b)].abs_err.iloc[0]
            d = ea - eb; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
            loo.loc[(loo["sample"] == lab_) & (loo.model == a), "diff_vs_nonspatial"] = d.mean()
            loo.loc[(loo["sample"] == lab_) & (loo.model == a), "diff_ci95"] = f"[{np.quantile(bs, .025):.1f}; {np.quantile(bs, .975):.1f}]"
    loo = loo.drop(columns="abs_err")
    loo.round(3).to_csv(TABLES / "T3_10_loo_cross_section.csv", index=False)
    print(loo.round(2).to_string())

    # ---------- B
    changed = set(panel.loc[panel.boundary_changed_2024, "territory"])
    df = make_panel(panel, units, W, T)
    fc = forecast(df, changed)
    fc.to_csv(CLEAN / "district_forecasts.csv", index=False)
    models = ["persistence", "linear_nonspatial", "linear_spatial", "rf_nonspatial", "rf_spatial"]
    rows = []
    for sub, m_ in [("all test years", fc.target_year > 0), ("2019 (pre-COVID)", fc.target_year == 2019),
                    ("2022-2025 (post-COVID)", fc.target_year >= 2022)]:
        q = fc[m_]
        r = {"subset": sub, "n": len(q)}
        for m in models:
            r[f"MAE_{m}"] = (q[m] - q.sdr_next).abs().mean()
        for a, b in [("rf_spatial", "rf_nonspatial"), ("linear_spatial", "linear_nonspatial"),
                     ("rf_spatial", "persistence"), ("rf_nonspatial", "persistence")]:
            d, lo, hi = cluster_boot((q[a] - q.sdr_next).abs().values, (q[b] - q.sdr_next).abs().values,
                                     q.territory.values, rng)
            r[f"{a}_minus_{b}"] = d; r[f"{a}_minus_{b}_ci"] = f"[{lo:.1f}; {hi:.1f}]"
            r[f"{a}_minus_{b}_significant"] = bool(hi < 0 or lo > 0)
        rows.append(r)
    comp = pd.DataFrame(rows)
    comp.round(2).to_csv(TABLES / "T3_09_spatial_vs_nonspatial_forecast.csv", index=False)
    print(comp.round(2).T.to_string())

    # ---------- figure F23: MAE by model and test year
    byy = fc.groupby("target_year").apply(lambda q: pd.Series({m: (q[m] - q.sdr_next).abs().mean() for m in models}))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    col = {"persistence": sa.INK2, "linear_nonspatial": "#f5c766", "linear_spatial": "#eda100",
           "rf_nonspatial": "#8fd6b8", "rf_spatial": "#1baf7a"}
    lab = {"persistence": "Persistence", "linear_nonspatial": "Linear, non-spatial", "linear_spatial": "Linear, + neighbours",
           "rf_nonspatial": "Random forest, non-spatial", "rf_spatial": "Random forest, + neighbours"}
    x = np.arange(len(byy)); w = 0.16
    for i, m in enumerate(models):
        ax.bar(x + (i - 2) * w, byy[m], width=w - 0.02, color=col[m], label=lab[m])
    ax.set_xticks(x); ax.set_xticklabels([f"{y}" + ("\n(32 rayons)" if y >= 2024 else "") for y in byy.index])
    ax.set_ylabel("MAE, SDR per 100 000"); ax.grid(axis="y", color=sa.GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(fontsize=7.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.set_title("One-year-ahead rayon forecasts: does knowing the neighbours help?", y=1.22)
    sa.finish(fig, "F23_spatial_vs_nonspatial_mae", src="Source: NSC KR yearbooks (table 2.39); expanding-window forecasts, origin year = target - 1.", y=-0.08)


if __name__ == "__main__":
    main()
