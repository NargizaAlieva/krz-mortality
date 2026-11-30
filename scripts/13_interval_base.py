"""Task 4 step 1: rolling out-of-sample base predictions for prediction-interval methods.

For every target (ihd, cvd, allc), horizon h (1, 3) and target year T = 2006..2022 (expanding window,
training only on transitions that end at or before the origin T - h, exactly as in Task 2) we store,
for each country x sex series:
  y         realised dy = log SDR(T) - log SDR(T-h)
  yhat      random-forest point forecast of dy (the Task 2 model, full feature set)
  oob_sd    SD of the forest's out-of-bag residuals on the training set      (Gaussian baseline)
  tree_sd   SD of the individual trees' predictions for this row             (normalisation, ablation)
  qrf_*     quantile regression forest quantiles (Meinshausen 2006) from the same forest
  gbm_*     gradient-boosting quantile regression (pinball loss), one model per quantile
plus wall-clock time of every component. Interval construction (cheap) is done in 14_intervals.py.

Usage: python scripts/13_interval_base.py [--seed 42] [--targets ihd,cvd,allc]
Output: data/clean/interval_base_seed<seed>.csv, tables/T4_00_runtime_seed<seed>.csv
"""
import argparse
import importlib.util
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
CLEAN, TABLES = ROOT / "data/clean", ROOT / "tables"
spec = importlib.util.spec_from_file_location("m05", ROOT / "scripts" / "05_models.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

QUANTS = [0.025, 0.05, 0.10, 0.90, 0.95, 0.975]          # for alpha = 0.05, 0.10, 0.20
YEARS = range(2006, 2023)
MIN_TRAIN = 200


def qrf_quantiles(rf, Xtr, ytr, Xte, qs):
    """Meinshausen (2006) quantile regression forest from a fitted sklearn forest:
    weight of training row i for test row j = mean over trees of 1{same leaf}/leaf size."""
    Ltr, Lte = rf.apply(Xtr), rf.apply(Xte)
    W = np.zeros((len(Xte), len(Xtr)))
    for t in range(Ltr.shape[1]):
        leaf_tr, leaf_te = Ltr[:, t], Lte[:, t]
        size = np.bincount(leaf_tr, minlength=max(leaf_tr.max(), leaf_te.max()) + 1).astype(float)
        match = leaf_te[:, None] == leaf_tr[None, :]
        W += match / np.where(size[leaf_te] > 0, size[leaf_te], 1)[:, None]
    W /= Ltr.shape[1]
    order = np.argsort(ytr); ys = ytr[order]; cw = np.cumsum(W[:, order], axis=1)
    cw /= cw[:, -1:]
    return {q: ys[np.minimum((cw < q).sum(axis=1), len(ys) - 1)] for q in qs}


def run(seed, targets):
    panel = pd.read_csv(CLEAN / "panel_country_sex_year.csv")
    rows, times = [], []
    for target in targets:
        for h in (1, 3):
            feat = M.make_features(panel, target, h)
            X = M.feature_list(target, "full")
            lab = feat[feat.dy.notna()]
            for T in YEARS:
                tr, te = lab[lab.target_year <= T - h], lab[lab.target_year == T]
                if len(tr) < MIN_TRAIN or te.empty:
                    continue
                t0 = time.perf_counter()
                imp = SimpleImputer(strategy="median", add_indicator=True).fit(tr[X])
                Xtr, Xte = imp.transform(tr[X]), imp.transform(te[X])
                ytr = tr.dy.values
                rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, oob_score=True,
                                           n_jobs=-1, random_state=seed).fit(Xtr, ytr)
                yhat = rf.predict(Xte)
                t_rf = time.perf_counter() - t0
                t0 = time.perf_counter()
                per_tree = np.stack([e.predict(Xte) for e in rf.estimators_])
                oob_sd = np.std(ytr - rf.oob_prediction_)
                t_sd = time.perf_counter() - t0
                t0 = time.perf_counter()
                q_rf = qrf_quantiles(rf, Xtr, ytr, Xte, QUANTS)
                t_qrf = time.perf_counter() - t0
                t0 = time.perf_counter()
                q_gb = {}
                for q in QUANTS:
                    gb = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                                       max_depth=4, min_samples_leaf=20, random_state=seed)
                    q_gb[q] = gb.fit(Xtr, ytr).predict(Xte)
                t_gb = time.perf_counter() - t0
                out = te[["country", "sex", "year", "target_year", "y_t", "y_next"]].copy()
                out["target"], out["h"], out["y"], out["yhat"] = target, h, te.dy.values, yhat
                out["oob_sd"], out["tree_sd"] = oob_sd, per_tree.std(axis=0)
                for q in QUANTS:
                    out[f"qrf_{q}"] = q_rf[q]; out[f"gbm_{q}"] = q_gb[q]
                out["n_train"] = len(tr)
                rows.append(out)
                times.append(dict(target=target, h=h, T=T, n_train=len(tr), n_test=len(te), rf_fit_s=t_rf,
                                  tree_sd_s=t_sd, qrf_s=t_qrf, gbm_6quantiles_s=t_gb))
            print(target, h, "done", flush=True)
    base = pd.concat(rows, ignore_index=True)
    base.to_csv(CLEAN / f"interval_base_seed{seed}.csv", index=False)
    pd.DataFrame(times).to_csv(TABLES / f"T4_00_runtime_seed{seed}.csv", index=False)

    # memory footprint of one representative fit (IHD, h=3, T=2022)
    feat = M.make_features(panel, "ihd", 3); X = M.feature_list("ihd", "full")
    tr = feat[feat.dy.notna() & (feat.target_year <= 2019)]; te = feat[feat.dy.notna() & (feat.target_year == 2022)]
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(tr[X])
    Xtr, Xte = imp.transform(tr[X]), imp.transform(te[X])
    mem = {}
    tracemalloc.start()
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, oob_score=True,
                               n_jobs=1, random_state=seed).fit(Xtr, tr.dy.values)
    mem["rf_fit_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.reset_peak()
    qrf_quantiles(rf, Xtr, tr.dy.values, Xte, QUANTS)
    mem["qrf_weights_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.reset_peak()
    for q in QUANTS:
        HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05, max_depth=4,
                                      min_samples_leaf=20, random_state=seed).fit(Xtr, tr.dy.values)
    mem["gbm_6quantiles_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    pd.Series(mem).to_csv(TABLES / f"T4_00_memory_seed{seed}.csv")
    print(mem)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--targets", default="ihd,cvd,allc")
    a = ap.parse_args()
    run(a.seed, a.targets.split(","))
