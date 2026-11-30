"""Data for the website's programme simulator (Kyrgyzstan, both sexes).

No new model fitting: everything is taken from outputs of scripts 05-06.

S1_simulator_baseline.csv
    The "no programme" baseline for 2023-2027, by target (ihd, cvd = stroke, allc) and model.
    - 2023 and 2025: the saved one- and three-year-ahead forecasts from origin 2022 (T2_05).
    - 2024: log-linear interpolation between them (kind = interpolated).
    - 2026-2027: the 2023->2025 log slope continued (kind = extrapolated); the models were not trained
      for these horizons.
    The band is "normal forecast error": the 90th percentile q of |log(y_next / forecast)| over the
    pre-COVID expanding-window test years 2018-2019 (all 29 countries, all sexes, same model, target
    and horizon; predictions_rolling_2018_2022.csv). The band is forecast x exp(+-q). COVID years are
    left out on purpose: the band describes an ordinary year, so a shock such as 2020 falls outside it.
    That is the point of the "was the change unusual?" check. For h = 2, q is interpolated on the
    sqrt(h) scale; for h = 4, 5 it is scaled by sqrt(h / 3).
    Deaths: registered deaths in 2022 x (SDR_t / SDR_2022). This holds population size and age
    structure at 2022, so it is an approximation.

S2_simulator_history.csv
    Kyrgyzstan's one-year-ahead test forecasts for 2018-2022, with the same h = 1 band and the
    registered value. This is the "was the change unusual?" check.

Usage: python scripts/17_simulator_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C, T = ROOT / "data/clean", ROOT / "tables"
MODELS = ["random_forest", "linear", "xgboost"]
CAUSE = {"ihd": "Ischaemic heart disease", "cvd": "Cerebrovascular diseases", "allc": "All causes"}

roll = pd.read_csv(C / "predictions_rolling_2018_2022.csv")
roll = roll[roll.features == "full"]
fc = pd.read_csv(T / "T2_05_kgz_forecasts.csv")
fc = fc[(fc.country == "KGZ") & (fc.sex == "both")]
mdb = pd.read_csv(C / "mdb_kgz_long.csv")
deaths22 = (mdb[(mdb.metric == "deaths") & (mdb.sex == "both") & (mdb.age_group == "TOTAL") & (mdb.year == 2022)]
            .set_index("cause").value)


def err_q(target, model, h):
    r = roll[(roll.target == target) & (roll.horizon == h) & (roll.target_year <= 2019)]
    q = float(np.log(r.y_next / r[model]).abs().quantile(0.90))
    return -q, q, len(r)


rows, hist = [], []
for tg in CAUSE:
    f1 = fc[(fc.target == tg) & (fc.forecast_year == 2023)].iloc[0]
    f3 = fc[(fc.target == tg) & (fc.forecast_year == 2025)].iloc[0]
    y22, d22 = float(f1.y_t), float(deaths22[CAUSE[tg]])
    for m in MODELS:
        q1, q3 = err_q(tg, m, 1), err_q(tg, m, 3)
        l1, l3 = np.log(f1[m]), np.log(f3[m])
        slope = (l3 - l1) / 2
        logy = {2023: l1, 2024: (l1 + l3) / 2, 2025: l3, 2026: l3 + slope, 2027: l3 + 2 * slope}
        kind = {2023: "model h=1", 2024: "interpolated", 2025: "model h=3", 2026: "extrapolated", 2027: "extrapolated"}
        rows.append(dict(target=tg, model=m, year=2022, h=0, kind="registered", sdr=y22, lo=y22, hi=y22,
                         deaths=d22, n_errors=0))
        for yr, ly in logy.items():
            h = yr - 2022
            if h in (1, 3):
                lo, hi, n = q1 if h == 1 else q3
            elif h == 2:
                w = (np.sqrt(2) - 1) / (np.sqrt(3) - 1)
                lo, hi, n = q1[0] + w * (q3[0] - q1[0]), q1[1] + w * (q3[1] - q1[1]), 0
            else:
                s = np.sqrt(h / 3)
                lo, hi, n = q3[0] * s, q3[1] * s, 0
            y = float(np.exp(ly))
            rows.append(dict(target=tg, model=m, year=yr, h=h, kind=kind[yr], sdr=y, lo=y * np.exp(lo),
                             hi=y * np.exp(hi), deaths=d22 * y / y22, n_errors=n))
        lo1, hi1, _ = q1
        k = roll[(roll.target == tg) & (roll.horizon == 1) & (roll.country == "KGZ") & (roll.sex == "both")]
        for _, x in k.sort_values("target_year").iterrows():
            p = float(x[m])
            hist.append(dict(target=tg, model=m, origin=int(x.year), year=int(x.target_year), forecast=p,
                             lo=p * np.exp(lo1), hi=p * np.exp(hi1), registered=float(x.y_next),
                             verdict="above band" if x.y_next > p * np.exp(hi1) else
                             "below band" if x.y_next < p * np.exp(lo1) else "inside band"))

S1, S2 = pd.DataFrame(rows), pd.DataFrame(hist)
S1.round(3).to_csv(T / "S1_simulator_baseline.csv", index=False)
S2.round(3).to_csv(T / "S2_simulator_history.csv", index=False)
pd.set_option("display.width", 200)
print(S1[S1.model == "random_forest"].round(1).to_string(index=False))
print(S2[S2.model == "random_forest"].round(1).to_string(index=False))
