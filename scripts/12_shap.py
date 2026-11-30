"""Task 3 step 4: SHAP (Shapley additive explanations) without the `shap` package.

Interventional Shapley values: v(S) = E_b[ f(x_S, b_{-S}) ] over a background sample b.
 * exact enumeration of all 2^p coalitions when p <= 11 (rayon model, 9 features)
 * antithetic permutation sampling otherwise (Task 2 model, 19 features)
Both satisfy efficiency exactly: sum_j phi_j = f(x) - E_b f(b)  (checked below). The sampling estimator is
also validated against the exact values on the rayon model.

A. Rayon cross-section, SDR 2016-2019: random forest on covariates + neighbours' values (as in T3_10).
B. Task 2 model: random forest, ischaemic heart disease, 3-year-ahead (models/ihd_h3_random_forest.joblib),
   explained for every country's latest origin year (2022 -> forecast 2025), both sexes.
Outputs: tables/T3_11..T3_14, figures/F24, F25
"""
import importlib.util
import itertools
import math
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
CLEAN, TABLES, FIG = ROOT / "data/clean", ROOT / "tables", ROOT / "figures"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


sa = load("sa", "10_spatial_analysis.py")
SEED = 42


# ---------------------------------------------------------------------------------------------- estimators
def shapley_exact(f, X, B):
    """X: rows to explain (n, p); B: background (m, p). Returns phi (n, p) and base value."""
    n, p = X.shape
    subsets = list(itertools.product([0, 1], repeat=p))
    masks = np.array(subsets, dtype=bool)                                 # (2^p, p)
    idx = {s: i for i, s in enumerate(subsets)}
    base = f(B).mean()
    phi = np.zeros((n, p))
    for r in range(n):
        # value of every coalition for row r
        Z = np.where(masks[:, None, :], X[r][None, None, :], B[None, :, :]).reshape(-1, p)
        v = f(Z).reshape(len(masks), len(B)).mean(axis=1)
        for j in range(p):
            tot = 0.0
            for s, m in zip(subsets, masks):
                if m[j]:
                    continue
                k = int(m.sum())
                w = math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p)
                s1 = list(s); s1[j] = 1
                tot += w * (v[idx[tuple(s1)]] - v[idx[s]])
            phi[r, j] = tot
    return phi, base


def shapley_sampling(f, X, B, n_perm=64, rng=None):
    """Antithetic permutation sampling (Strumbelj & Kononenko 2014; Mitchell et al. 2022)."""
    rng = rng or np.random.default_rng(SEED)
    n, p = X.shape
    base = f(B).mean()
    phi = np.zeros((n, p))
    for r in range(n):
        perms = [rng.permutation(p) for _ in range(n_perm // 2)]
        perms += [q[::-1] for q in perms]                                 # antithetic pairs
        Z = []
        for q in perms:
            cur = B.copy()
            Z.append(cur.copy())
            for j in q:
                cur[:, j] = X[r, j]
                Z.append(cur.copy())
        v = f(np.vstack(Z)).reshape(len(perms), p + 1, len(B)).mean(axis=2)
        for k, q in enumerate(perms):
            phi[r, q] += np.diff(v[k])
        phi[r] /= len(perms)
    return phi, base


# ---------------------------------------------------------------------------------------------- plotting
def beeswarm(ax, phi, Xv, names, order, cmap="coolwarm"):
    for row, j in enumerate(order[::-1]):
        x = phi[:, j]; v = Xv[:, j]
        finite = np.isfinite(v)
        c = np.full(len(v), 0.5)
        if finite.sum() > 1:
            rk = pd.Series(v[finite]).rank(pct=True).values
            c[finite] = rk
        jitter = np.random.default_rng(j).uniform(-0.28, 0.28, len(x))
        sc = ax.scatter(x, row + jitter, c=c, cmap=plt.get_cmap("RdBu_r"), vmin=0, vmax=1, s=12, lw=0.3,
                        edgecolor=sa.SURF)
        ax.scatter(x[~finite], row + jitter[~finite], s=12, color="#bdbcb7", lw=0)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([names[j] for j in order[::-1]])
    ax.axvline(0, color=sa.INK2, lw=0.8); ax.grid(axis="x", color=sa.GRID, lw=0.6)
    return sc


def main():
    rng = np.random.default_rng(SEED)
    # ================================================================== A. rayon model
    panel = pd.read_csv(CLEAN / "district_panel.csv")
    units = pd.read_csv(CLEAN / "district_units.csv").sort_values("territory").reset_index(drop=True)
    nb = pd.read_csv(CLEAN / "district_neighbours.csv")
    T = list(units.territory); W = sa.weights(T, nb)
    cs = panel[panel.year.between(2016, 2019)].groupby("territory")[["sdr", "cbr", "imr"]].mean().loc[T]
    cs["log_density"] = np.log(units.set_index("territory").loc[T, "density_per_km2"].values)
    cs["dist_bishkek_km"] = units.set_index("territory").loc[T, "dist_bishkek_km"].values
    xv = ["cbr", "imr", "log_density", "dist_bishkek_km"]
    X = np.column_stack([cs[xv].values, W @ cs.sdr.values, W @ cs[xv].values])
    names = ["Birth rate", "Infant mortality", "log population density", "Distance to Bishkek",
             "Neighbours' SDR", "Neighbours' birth rate", "Neighbours' infant mortality",
             "Neighbours' log density", "Neighbours' distance to Bishkek"]
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.6, random_state=SEED, n_jobs=-1)
    rf.fit(X, cs.sdr.values)
    f = lambda Z: rf.predict(Z)
    phi, base = shapley_exact(f, X, X)
    gap = np.abs(phi.sum(1) + base - f(X)).max()
    phi_s, base_s = shapley_sampling(f, X, X, n_perm=64, rng=rng)
    agree = np.corrcoef(phi.ravel(), phi_s.ravel())[0, 1]
    mae_s = np.abs(phi - phi_s).mean()
    print(f"rayon model: efficiency gap {gap:.2e}; sampling vs exact r={agree:.4f}, mean |diff|={mae_s:.2f}")
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(phi).mean(0),
                        "share_pct": np.abs(phi).mean(0) / np.abs(phi).mean(0).sum() * 100}).sort_values("mean_abs_shap", ascending=False)
    imp["group"] = np.where(imp.feature.str.startswith("Neighbours"), "spatial (neighbours)", "own rayon")
    imp.round(3).to_csv(TABLES / "T3_11_shap_rayon_importance.csv", index=False)
    pd.DataFrame(phi, columns=names, index=T).assign(base=base, prediction=f(X), observed=cs.sdr.values) \
        .round(2).to_csv(TABLES / "T3_12_shap_rayon_values.csv")
    print(imp.round(2).to_string())
    pd.DataFrame([dict(check="efficiency |sum(phi)+base-f(x)| max", value=gap),
                  dict(check="sampling (64 antithetic perms) vs exact: correlation", value=agree),
                  dict(check="sampling vs exact: mean abs difference (SDR units)", value=mae_s)]) \
        .to_csv(TABLES / "T3_13_shap_validation.csv", index=False)

    # ================================================================== B. Task 2 model (IHD, h=3)
    M = load("m05", "05_models.py")
    pnl = pd.read_csv(CLEAN / "panel_country_sex_year.csv")
    feat = M.make_features(pnl, "ihd", 3)
    art = joblib.load(ROOT / "models" / "ihd_h3_random_forest.joblib")
    model, F = art["model"], art["features"]
    train = feat[feat.dy.notna() & (feat.target_year <= 2022)]
    Bk = train[F].sample(40, random_state=SEED).values.astype(float)
    ex = feat[(feat.year == 2022) & (feat.sex == "both") & feat.lvl.notna()].copy()
    Xe = ex[F].values.astype(float)
    g = lambda Z: model.predict(pd.DataFrame(Z, columns=F))
    phi2, base2 = shapley_sampling(g, Xe, Bk, n_perm=48, rng=rng)
    gap2 = np.abs(phi2.sum(1) + base2 - g(Xe)).max()
    print(f"Task 2 model: {len(ex)} countries explained; efficiency gap {gap2:.2e}")
    nice = {"lvl": "Current IHD level (log SDR)", "d1": "IHD change, last year", "d3": "IHD change, last 3 years",
            "log_cvd": "Stroke level (log SDR)", "log_allc": "All-cause level (log SDR)", "male": "Sex: male",
            "female": "Sex: female", "covid_t": "Origin year is COVID", "log_gdp": "log GDP per capita",
            "pop65_pct": "Population 65+ (%)", "alcohol_l": "Alcohol (litres)", "health_exp_gdp": "Health spending (% GDP)",
            "oop_pct": "Out-of-pocket share (%)", "beds_100k": "Hospital beds", "physicians_100k": "Physicians",
            "unemployment": "Unemployment", "gini": "Gini", "obesity_pct": "Obesity (%)", "measles_vacc": "Measles vaccination"}
    imp2 = pd.DataFrame({"feature": [nice[c] for c in F], "code": F, "mean_abs_shap_logpts": np.abs(phi2).mean(0)})
    imp2["mean_abs_shap_pct"] = imp2.mean_abs_shap_logpts * 100
    kg = ex.reset_index(drop=True).country.eq("KGZ").values
    imp2["kgz_shap_pct"] = phi2[kg][0] * 100
    imp2["kgz_value"] = Xe[kg][0]
    imp2 = imp2.sort_values("mean_abs_shap_logpts", ascending=False)
    imp2.round(4).to_csv(TABLES / "T3_14_shap_task2_ihd_h3.csv", index=False)
    print(imp2.round(3).to_string())
    kgz_pred = g(Xe[kg])[0]
    print(f"KGZ: base {base2*100:.1f}%, prediction {kgz_pred*100:.1f}% change in log IHD SDR 2022->2025")

    # ---- same explanation for the other two Task 2 targets (3-year-ahead random forest)
    allt = [imp2.assign(target="ihd")[["target", "feature", "mean_abs_shap_pct", "kgz_shap_pct"]]]
    for tgt in ["cvd", "allc"]:
        ft = M.make_features(pnl, tgt, 3)
        a = joblib.load(ROOT / "models" / f"{tgt}_h3_random_forest.joblib")
        mt, Ft = a["model"], a["features"]
        trn = ft[ft.dy.notna() & (ft.target_year <= 2022)]
        bk = trn[Ft].sample(40, random_state=SEED).values.astype(float)
        ext = ft[(ft.year == 2022) & (ft.sex == "both") & ft.lvl.notna()].reset_index(drop=True)
        gt = lambda Z, mt=mt, Ft=Ft: mt.predict(pd.DataFrame(Z, columns=Ft))
        ph, b0 = shapley_sampling(gt, ext[Ft].values.astype(float), bk, n_perm=48, rng=rng)
        assert np.abs(ph.sum(1) + b0 - gt(ext[Ft].values.astype(float))).max() < 1e-9
        nm = dict(nice, lvl=f"Current {tgt} level (log SDR)", log_ihd="IHD level (log SDR)",
                  d1=f"{tgt} change, last year", d3=f"{tgt} change, last 3 years")
        k = ext.country.eq("KGZ").values
        allt.append(pd.DataFrame({"target": tgt, "feature": [nm.get(c, c) for c in Ft],
                                  "mean_abs_shap_pct": np.abs(ph).mean(0) * 100,
                                  "kgz_shap_pct": ph[k][0] * 100 if k.any() else np.nan}))
    allt = pd.concat(allt)
    allt["rank"] = allt.groupby("target").mean_abs_shap_pct.rank(ascending=False).astype(int)
    allt.sort_values(["target", "rank"]).round(3).to_csv(TABLES / "T3_16_shap_task2_all_targets.csv", index=False)
    print(allt[allt["rank"] <= 5].sort_values(["target", "rank"]).round(2).to_string())

    # ================================================================== figures
    # F24 rayon model
    order = np.argsort(-np.abs(phi).mean(0))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.75})
    ax = axes[0]; im_ = imp.iloc[::-1]
    ax.barh(im_.feature, im_.mean_abs_shap, color=["#2a78d6" if g_ == "spatial (neighbours)" else "#9e9d98" for g_ in im_.group])
    for y_, v_ in enumerate(im_.mean_abs_shap):
        ax.text(v_ + 0.5, y_, f"{v_:.0f}", va="center", fontsize=7.5, color=sa.INK2)
    ax.set_xlabel("Mean |SHAP|, SDR per 100 000"); ax.grid(axis="x", color=sa.GRID, lw=0.6)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2a78d6", label="Neighbours (spatial)"),
                       plt.Rectangle((0, 0), 1, 1, color="#9e9d98", label="Own rayon")], fontsize=7.5, loc="lower right")
    ax.set_xlim(0, imp.mean_abs_shap.max() * 1.15)
    ax.set_title("What explains rayon differences, SDR 2016-2019", fontsize=9.5)
    sc = beeswarm(axes[1], phi, X, names, order)
    axes[1].set_xlabel("SHAP value (effect on predicted SDR per 100 000)")
    cb = fig.colorbar(sc, ax=axes[1], fraction=0.03, pad=0.01); cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"])
    cb.set_label("Feature value (rank)"); cb.outline.set_visible(False)
    axes[1].set_title("Each dot = one rayon", fontsize=9.5)
    sa.finish(fig, "F24_shap_rayon_model", src="Exact interventional Shapley values (all 512 coalitions, background = 41 rayons); random forest, 500 trees. Source: NSC KR yearbooks.", y=-0.04)

    # F25 Task 2 model
    order2 = np.argsort(-np.abs(phi2).mean(0))[:12]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.9})
    sc = beeswarm(axes[0], phi2 * 100, Xe, [nice[c] for c in F], order2)
    axes[0].set_xlabel("SHAP value, percentage points of predicted 3-year change")
    axes[0].set_title(f"Ischaemic heart disease model, {len(ex)} countries (origin 2022)", fontsize=9.5)
    cb = fig.colorbar(sc, ax=axes[0], fraction=0.03, pad=0.01); cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"])
    cb.outline.set_visible(False); cb.set_label("Feature value (rank); grey = missing")
    # KGZ waterfall
    ax = axes[1]; pk = phi2[kg][0] * 100
    top = np.argsort(-np.abs(pk))[:8]; rest = pk.sum() - pk[top].sum()
    labels = [f"{nice[F[j]]} = {Xe[kg][0][j]:.2f}" if np.isfinite(Xe[kg][0][j]) else f"{nice[F[j]]} = missing" for j in top] + ["Other 11 features"]
    vals = list(pk[top]) + [rest]
    start = base2 * 100
    cum = start
    for i, (l_, v_) in enumerate(zip(labels, vals)):
        ax.barh(len(vals) - i, v_, left=cum, color="#e34948" if v_ > 0 else "#2a78d6", height=0.6)
        ax.text(max(cum, cum + v_) + 0.15, len(vals) - i, f"{v_:+.1f}", va="center", fontsize=7.3, color=sa.INK2)
        cum += v_
    ax.set_yticks(range(len(vals), 0, -1)); ax.set_yticklabels(labels, fontsize=7.3)
    ax.axvline(start, color=sa.INK2, lw=0.8, ls=(0, (3, 3))); ax.axvline(cum, color=sa.INK, lw=1)
    ax.text(start, len(vals) + 0.9, f"average of all rows: {start:+.1f}%", ha="left", fontsize=7, color=sa.INK2)
    ax.text(cum, 0.2, f"Kyrgyzstan\n{cum:+.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_ylim(-0.4, len(vals) + 1.5)
    ax.set_xlabel("Predicted change in IHD SDR 2022-2025 (log points x 100)"); ax.grid(axis="x", color=sa.GRID, lw=0.6)
    ax.set_title("Why the model predicts what it does for Kyrgyzstan", fontsize=9.5)
    sa.finish(fig, "F25_shap_task2_ihd", src="Permutation-sampling Shapley values (48 antithetic permutations, 40 background rows from the training set). Model: Task 2 random forest, IHD, 3-year-ahead.", y=-0.04)


if __name__ == "__main__":
    main()
