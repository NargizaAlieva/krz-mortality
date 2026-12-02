"""What-if grid for the website: how the saved Task 2 Random Forest (3 years ahead) responds to four factors.

For Kyrgyzstan (both sexes, origin 2022) the four predictors below are multiplied by 0.7, 0.8, ..., 1.3, and every
combination (7^4 = 2401) goes through the saved model (models/<target>_h3_random_forest.joblib, written by
scripts/07_robustness.py). All other features keep their 2022 values. The output is the model's 2025 forecast.

This is the model's response surface (an individual conditional expectation), not a causal effect:
the model learnt associations across 51 countries, and outside the range seen in training a Random Forest
stays flat.

Output: tables/S3_whatif_grid.csv (target, physicians, alcohol, obesity, gdp multipliers, forecast 2025, % vs 2022)
        tables/S3_whatif_ranges.csv (Kyrgyzstan 2022 values and the training range of each factor)
Usage: python scripts/18_whatif_grid.py
"""
import importlib.util
import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("m05", ROOT / "scripts" / "05_models.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

panel = pd.read_csv(ROOT / "data/clean/panel_country_sex_year.csv")
STEPS = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
FACT = ["physicians_100k", "alcohol_l", "obesity_pct", "gdp_pc_usd"]
rows, rng_rows = [], []
for tg in ["ihd", "cvd", "allc"]:
    feat = M.make_features(panel, tg, 3)
    art = joblib.load(ROOT / "models" / f"{tg}_h3_random_forest.joblib")
    model, F = art["model"], art["features"]
    base = feat[(feat.country == "KGZ") & (feat.sex == "both") & (feat.year == 2022)]
    assert len(base) == 1, "Kyrgyzstan 2022 row missing"
    y22 = float(base.y_t.iloc[0])
    grid = []
    for mult in itertools.product(STEPS, repeat=len(FACT)):
        x = base.copy()
        for f, k in zip(FACT, mult):
            x[f] = x[f] * k
        x["log_gdp"] = np.log(x["gdp_pc_usd"])
        grid.append(x)
    X = pd.concat(grid, ignore_index=True)
    dy = model.predict(X[F])
    fc = y22 * np.exp(dy)
    for mult, v in zip(itertools.product(STEPS, repeat=len(FACT)), fc):
        rows.append(dict(target=tg, **{f: k for f, k in zip(FACT, mult)}, forecast_2025=v, pct_vs_2022=(v / y22 - 1) * 100))
    base_fc = fc[[i for i, mlt in enumerate(itertools.product(STEPS, repeat=len(FACT))) if all(k == 1.0 for k in mlt)][0]]
    print(f"{tg}: 2022 {y22:.1f}, model 2025 at current values {base_fc:.2f}, grid range {fc.min():.1f}-{fc.max():.1f}")
    train = feat[feat.dy.notna() & (feat.target_year <= 2022)]
    for f in FACT:
        rng_rows.append(dict(target=tg, factor=f, kgz_2022=float(base[f].iloc[0]),
                             train_p05=float(train[f].quantile(0.05)), train_p95=float(train[f].quantile(0.95))))

pd.DataFrame(rows).round(3).to_csv(ROOT / "tables" / "S3_whatif_grid.csv", index=False)
pd.DataFrame(rng_rows).round(2).to_csv(ROOT / "tables" / "S3_whatif_ranges.csv", index=False)
print(pd.DataFrame(rng_rows).round(1).to_string(index=False))
