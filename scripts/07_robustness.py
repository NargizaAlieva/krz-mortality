"""
Task 2 - Step 4: robustness checks.

1. Untouched back-test: the 2018-2022 test years were looked at while the design was fixed, so the same
   pipeline (no changes) is re-run on EARLIER test years 2012-2016, which were never used during development.
2. Seed stability: random forest and boosting re-run with 5 random seeds on the main setting.
3. Final models: fitted on all transitions ending <= 2022 and saved to models/ (joblib) for reuse.

Usage: python scripts/07_robustness.py
"""
import importlib
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = importlib.import_module("05_models")
ROOT = M.ROOT
TABLES, CLEAN = M.TABLES, M.CLEAN
MODELDIR = os.path.join(ROOT, "models")
os.makedirs(MODELDIR, exist_ok=True)
panel = pd.read_csv(os.path.join(CLEAN, "panel_country_sex_year.csv"))

# 1 -------------------------------------------------------------------------------------------
rows, sig = [], []
M.TEST_YEARS = [2012, 2013, 2014, 2015, 2016]
for target in ["ihd", "allc", "cvd"]:
    for h in (1, 3):
        feat = M.make_features(panel, target, h)
        res = M.rolling_forecast(feat, target, h, "full")
        rows += [{"target": target, "horizon": h, **r} for r in M.metrics(res, "back-test 2012-2016")]
        for m in ["drift", "linear", "random_forest", "xgboost"]:
            d, lo, hi = M.cluster_bootstrap_mae_diff(res, m)
            sig.append({"target": target, "horizon": h, "model": m, "mae_minus_persistence": d,
                        "ci95_lo": lo, "ci95_hi": hi, "significant_at_95": (hi < 0) or (lo > 0),
                        "n": len(res), "n_countries": res.country.nunique()})
        print("back-test done", target, h, flush=True)
bt = pd.DataFrame(rows)
bt["booster_impl"] = M.BOOSTER
bt.round(3).to_csv(os.path.join(TABLES, "T2_09_backtest_2012_2016_metrics.csv"), index=False)
pd.DataFrame(sig).round(4).to_csv(os.path.join(TABLES, "T2_10_backtest_2012_2016_significance.csv"), index=False)

# 2 -------------------------------------------------------------------------------------------
M.TEST_YEARS = [2018, 2019]
seed_rows = []
feat = M.make_features(panel, "ihd", 3)
for seed in [1, 7, 42, 123, 2024]:
    M.SEED = seed
    res = M.rolling_forecast(feat, "ihd", 3, "full")
    for m in ["random_forest", "xgboost"]:
        seed_rows.append({"seed": seed, "model": m, "MAE": (res[m] - res.y_next).abs().mean(),
                          "RMSE": np.sqrt(((res[m] - res.y_next) ** 2).mean())})
seeds = pd.DataFrame(seed_rows)
seeds.round(3).to_csv(os.path.join(TABLES, "T2_11_seed_stability_ihd_h3.csv"), index=False)
M.SEED = 42

# 3 -------------------------------------------------------------------------------------------
for target in ["ihd", "allc", "cvd"]:
    for h in (1, 3):
        feat = M.make_features(panel, target, h)
        lab = feat[feat["dy"].notna() & (feat["target_year"] <= 2022)]
        X = M.feature_list(target)
        for name, mdl in M.models().items():
            mdl.fit(lab[X], lab["dy"])
            joblib.dump({"model": mdl, "features": X, "target": target, "horizon": h,
                         "label": "log SDR(t+h) - log SDR(t)", "trained_on_target_years": "<=2022",
                         "booster_impl": M.BOOSTER if name == "xgboost" else None},
                        os.path.join(MODELDIR, f"{target}_h{h}_{name}.joblib"), compress=3)

print(bt.pivot_table(index=["target", "horizon"], columns="model", values="MAE").round(1).to_string())
print(pd.DataFrame(sig).round(2).to_string())
print(seeds.groupby("model")[["MAE", "RMSE"]].agg(["mean", "std", "min", "max"]).round(2).to_string())
