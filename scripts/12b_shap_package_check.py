"""Task 3 (optional check): cross-check the project's own SHAP implementation (scripts/12_shap.py)
against the `shap` package. Not needed to reproduce the results; requires `pip install shap` (checked with 0.54.1).

Usage: python scripts/12b_shap_package_check.py            -> tables/T3_17_shap_package_check.csv
(optionally: python scripts/12b_shap_package_check.py <project root> <extra site-packages dir>)
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
if len(sys.argv) > 2:
    sys.path.append(sys.argv[2])          # appended: numpy/sklearn etc. still come from the project venv
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


own = load("own", "12_shap.py")
sa = own.sa
SEED = 42
print("shap", shap.__version__)

# ---------------- A. rayon model: exact interventional SHAP, background = all 41 rayons
panel = pd.read_csv(ROOT / "data/clean/district_panel.csv")
units = pd.read_csv(ROOT / "data/clean/district_units.csv").sort_values("territory").reset_index(drop=True)
nb = pd.read_csv(ROOT / "data/clean/district_neighbours.csv")
T = list(units.territory); W = sa.weights(T, nb)
cs = panel[panel.year.between(2016, 2019)].groupby("territory")[["sdr", "cbr", "imr"]].mean().loc[T]
cs["log_density"] = np.log(units.set_index("territory").loc[T, "density_per_km2"].values)
cs["dist_bishkek_km"] = units.set_index("territory").loc[T, "dist_bishkek_km"].values
xv = ["cbr", "imr", "log_density", "dist_bishkek_km"]
X = np.column_stack([cs[xv].values, W @ cs.sdr.values, W @ cs[xv].values])
rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.6, random_state=SEED, n_jobs=-1)
rf.fit(X, cs.sdr.values)
phi_own, base_own = own.shapley_exact(lambda Z: rf.predict(Z), X, X)

tree = shap.TreeExplainer(rf, data=X, feature_perturbation="interventional")
phi_tree = tree.shap_values(X, check_additivity=True)
exact = shap.explainers.Exact(lambda Z: rf.predict(Z), shap.maskers.Independent(X, max_samples=len(X)))
phi_ex = exact(X).values

def cmp(a, b):
    return dict(max_abs_diff=float(np.abs(a - b).max()), corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))

rows = [dict(model="rayon RF (9 features)", comparison="own exact vs shap.TreeExplainer (interventional)", **cmp(phi_own, phi_tree)),
        dict(model="rayon RF (9 features)", comparison="own exact vs shap.explainers.Exact", **cmp(phi_own, phi_ex))]
print("base own", base_own, "base tree", float(np.ravel(tree.expected_value)[0]))
imp_own = np.abs(phi_own).mean(0); imp_tree = np.abs(phi_tree).mean(0)
print("rank order identical:", list(np.argsort(-imp_own)) == list(np.argsort(-imp_tree)))

# ---------------- B. Task 2 model (IHD, h=3 RF pipeline): sampling estimators on both sides
M = load("m05", "05_models.py")
pnl = pd.read_csv(ROOT / "data/clean/panel_country_sex_year.csv")
feat = M.make_features(pnl, "ihd", 3)
art = joblib.load(ROOT / "models/ihd_h3_random_forest.joblib")
model, F = art["model"], art["features"]
train = feat[feat.dy.notna() & (feat.target_year <= 2022)]
Bk = train[F].sample(40, random_state=SEED).values.astype(float)
ex = feat[(feat.year == 2022) & (feat.sex == "both") & feat.lvl.notna()].copy()
Xe = ex[F].values.astype(float)
g = lambda Z: model.predict(pd.DataFrame(Z, columns=F))
phi2_own, base2 = own.shapley_sampling(g, Xe, Bk, n_perm=48, rng=np.random.default_rng(SEED))
perm = shap.explainers.Permutation(g, shap.maskers.Independent(Bk, max_samples=len(Bk)), seed=SEED)
phi2_shap = perm(Xe, max_evals=2 * len(F) * 200 + 1).values
rows.append(dict(model="Task 2 RF, IHD h=3 (19 features, 29 countries)",
                 comparison="own permutation sampling vs shap PermutationExplainer", **cmp(phi2_own, phi2_shap)))
i_own, i_shap = np.abs(phi2_own).mean(0), np.abs(phi2_shap).mean(0)
top_own, top_shap = [F[j] for j in np.argsort(-i_own)[:5]], [F[j] for j in np.argsort(-i_shap)[:5]]
print("top-5 own :", top_own); print("top-5 shap:", top_shap)
print("mean|SHAP| pct own :", dict(zip(top_own, (np.sort(i_own)[::-1][:5] * 100).round(2))))
print("mean|SHAP| pct shap:", dict(zip(top_shap, (np.sort(i_shap)[::-1][:5] * 100).round(2))))
kg = ex.country.eq("KGZ").values
print("KGZ own :", dict(zip(F, (phi2_own[kg][0] * 100).round(1))))
print("KGZ shap:", dict(zip(F, (phi2_shap[kg][0] * 100).round(1))))
rows.append(dict(model="Task 2 RF, IHD h=3", comparison="mean |SHAP| per feature, own vs shap", **cmp(i_own, i_shap)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(ROOT / "tables" / "T3_17_shap_package_check.csv", index=False)
