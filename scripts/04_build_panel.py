"""
Task 2 - Step 1: build the country-sex-year modelling panel.

Targets (WHO HFA-MDB, age-standardised death rates, all ages):
  ihd   - Ischaemic heart disease        (HFAMDB_437)  primary target
  cvd   - Cerebrovascular diseases       (HFAMDB_146)  secondary
  allc  - All causes                     (HFAMDB_113)  secondary (robust to cause-coding changes)
Predictors (WHO HFA-DB, country level, known at year t):
  share 65+, GDP per capita, alcohol, health expenditure (% GDP), out-of-pocket share,
  hospital beds, physicians, unemployment, Gini, adult obesity, measles vaccination.

Each predictor is forward-filled within a country using PAST values only (never backward),
and `<var>_age` records how many years old the carried value is (0 = observed that year).

Usage: python scripts/04_build_panel.py --mdb /path/to/HFAMDB_Dataset --hfa /path/to/HFA_Dataset
Output: data/clean/panel_country_sex_year.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "data", "clean")
YEARS = range(2000, 2023)

TARGETS = {"HFAMDB_437": "ihd", "HFAMDB_146": "cvd", "HFAMDB_113": "allc"}
PREDICTORS = {
    "HFA_13": "pop65_pct", "HFA_33": "gdp_pc_usd", "HFA_426": "alcohol_l", "HFA_565": "health_exp_gdp",
    "HFA_584": "oop_pct", "HFA_476": "beds_100k", "HFA_494": "physicians_100k", "HFA_29": "unemployment",
    "HFA_617": "gini", "HFA_630": "obesity_pct", "HFA_609": "measles_vacc",
}


def read_parts(folder, prefix, codes):
    out = []
    for f in sorted(glob.glob(os.path.join(folder, f"{prefix} Data (table) part *.csv"))):
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
        out.append(d[d["Measure code"].isin(codes)])
    return pd.concat(out, ignore_index=True)


def main(mdb_dir, hfa_dir):
    countries = pd.read_excel(os.path.join(mdb_dir, "HFAMDB Metadata.xlsx"), "Countries")
    iso = dict(zip(countries["Code"], countries["Short name"]))

    # targets --------------------------------------------------------------------------------
    t = read_parts(mdb_dir, "HFAMDB", TARGETS)
    t = t[t["COUNTRY_REGION"].isin(iso) & (t["AGE_GRP"].fillna("TOTAL").isin(["", "TOTAL"]))]
    t["year"] = t["YEAR"].astype(int)
    t = t[t.year.isin(YEARS)]
    t["value"] = pd.to_numeric(t["VALUE"], errors="coerce")
    t["sex"] = t["SEX"].str.lower().replace({"all": "both"})
    tgt = (t.assign(var=t["Measure code"].map(TARGETS))
           .pivot_table(index=["COUNTRY_REGION", "sex", "year"], columns="var", values="value")
           .reset_index().rename(columns={"COUNTRY_REGION": "country"}))

    # predictors -------------------------------------------------------------------------------
    p = read_parts(hfa_dir, "HFA", PREDICTORS)
    p = p[p["COUNTRY_REGION"].isin(iso)]
    p = p[(p["SEX"].fillna("ALL") == "ALL") & (p["PLACE_RESIDENCE"].fillna("TOTAL") == "TOTAL")]
    p["year"] = pd.to_numeric(p["YEAR"], errors="coerce")
    p = p[p.year.between(1995, 2022)]
    p["value"] = pd.to_numeric(p["VALUE"], errors="coerce")
    pr = (p.assign(var=p["Measure code"].map(PREDICTORS))
          .pivot_table(index=["COUNTRY_REGION", "year"], columns="var", values="value").reset_index()
          .rename(columns={"COUNTRY_REGION": "country"}))
    grid = pd.MultiIndex.from_product([sorted(iso), range(1995, 2023)], names=["country", "year"]).to_frame(index=False)
    pr = grid.merge(pr, on=["country", "year"], how="left").sort_values(["country", "year"])
    for v in PREDICTORS.values():
        if v not in pr:
            pr[v] = np.nan
        obs_year = pr["year"].where(pr[v].notna())
        pr[v] = pr.groupby("country")[v].ffill()                       # past values only
        pr[f"{v}_age"] = pr["year"] - obs_year.groupby(pr["country"]).ffill()
    pr = pr[pr.year.isin(YEARS)]

    panel = tgt.merge(pr, on=["country", "year"], how="left")
    panel.insert(1, "country_name", panel["country"].map(iso))
    panel = panel.sort_values(["country", "sex", "year"])
    panel.to_csv(os.path.join(CLEAN, "panel_country_sex_year.csv"), index=False)

    cov = panel.groupby("country")[["ihd", "cvd", "allc"]].count()
    print(f"panel rows {len(panel):,}; countries {panel.country.nunique()}; "
          f"series with >=10 IHD years: {(panel.groupby(['country','sex']).ihd.count() >= 10).sum()}")
    print("predictor missing share after past-only filling:")
    print(panel[list(PREDICTORS.values())].isna().mean().round(3).to_string())
    return panel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mdb", required=True)
    ap.add_argument("--hfa", required=True)
    a = ap.parse_args()
    main(a.mdb, a.hfa)
