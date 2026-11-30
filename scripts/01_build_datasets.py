"""
Task 1 - Step 1: build clean, tidy datasets for Kyrgyzstan mortality analysis.

Inputs (see README for how to obtain them):
  --mdb   folder with the unzipped WHO Europe HFA-MDB export
          ("HFAMDB Data (table) part *.csv" + "HFAMDB Metadata.xlsx")
  data/raw/ghe/GHE2023_full_CentralAsia.csv      WHO GHE 2023 (xmart DEX_CMS/GHE_FULL_DD)
  data/raw/statkg_xml/*.xml                      NSC KR open-data exports (deaths by cause, by region)

Outputs (data/clean):
  mdb_kgz_long.csv          all MDB measures for Kyrgyzstan, tidy long format
  mdb_ca_panel.csv          MDB all-cause + selected causes, Central Asia + WHO Europe, totals
  ghe2023_ca_long.csv       GHE 2023, Central Asia, deaths/rates with uncertainty, cause hierarchy
  statkg_regions_long.csv   registered deaths by ICD-10 chapter, 9 regions + national, 2017-2021
  statkg_regions_total.csv  registered deaths, all causes, 9 regions, 2021-2025
  cause_dictionary.csv      MDB cause list with role (specific / aggregate / residual)

Usage:
  python scripts/01_build_datasets.py --mdb /path/to/HFAMDB_Dataset
"""
import argparse
import glob
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, INTERIM, CLEAN = (os.path.join(ROOT, "data", d) for d in ("raw", "interim", "clean"))

CENTRAL_ASIA = ["KGZ", "KAZ", "TJK", "TKM", "UZB"]

# ---------------------------------------------------------------------------
# MDB cause roles.  "specific" causes are mutually exclusive and are the only
# ones used to rank leading causes.  "aggregate" = ICD chapter or broad group
# (would double count).  "residual" = partly ill-defined / garbage groups that
# are reported but not ranked.
# ---------------------------------------------------------------------------
SPECIFIC = {
    "Ischaemic heart disease": "Ischaemic heart disease",
    "Cerebrovascular diseases": "Stroke (cerebrovascular)",
    "Chronic liver disease and cirrhosis": "Chronic liver disease & cirrhosis",
    "Chronic lower respiratory diseases": "Chronic lower respiratory diseases",
    "Pneumonia": "Pneumonia",
    "Influenza": "Influenza",
    "Other acute respiratory infections": "Other acute respiratory infections",
    "Tuberculosis": "Tuberculosis",
    "Intestinal infectious diseases": "Intestinal infections",
    "Viral hepatitis": "Viral hepatitis",
    "AIDS/HIV (as recorded by routine mortality statistics system)": "HIV/AIDS",
    "Meningitis": "Meningitis",
    "Meningococcal infection": "Meningococcal infection",
    "COVID-19": "COVID-19",
    "Diabetes mellitus": "Diabetes mellitus",
    "Malignant neoplasm of stomach": "Stomach cancer",
    "Malignant neoplasm of trachea, bronchus and lung": "Lung cancer",
    "Malignant neoplasm of breast": "Breast cancer",
    "Malignant neoplasm of cervix uteri": "Cervical cancer",
    "Malignant neoplasm of colon, rectum and anus": "Colorectal cancer",
    "Malignant neoplasm of liver and intrahepatic bile ducts": "Liver cancer",
    "Malignant neoplasm of esophagus": "Oesophageal cancer",
    "Malignant neoplasm of pancreas": "Pancreatic cancer",
    "Malignant neoplasm of prostate": "Prostate cancer",
    "Malignant neoplasm of ovary": "Ovarian cancer",
    "Malignant neoplasm of bladder": "Bladder cancer",
    "Malignant neoplasm of lip/oral cavity/pharynx": "Lip/oral/pharynx cancer",
    "Malignant melanoma of skin": "Melanoma",
    "Malignant neoplasm of other parts of uterus": "Uterine cancer",
    "Malignant neoplasm of lymphoid and haematopoietic tissue": "Lymphoid/haematopoietic cancer",
    "Ulcer of stomach and duodenum": "Peptic ulcer",
    "Asthma": "Asthma",
    "Alzheimer's disease and other degenerative diseases of nervous system": "Alzheimer & degenerative CNS",
    "Alcohol abuse (including alcoholic psychosis)": "Alcohol use disorders",
    "Drug dependence and toxicomania": "Drug dependence",
    "Congenital malformations and chromosomal abnormalities": "Congenital anomalies",
    "Motor vehicle traffic accidents": "Road traffic (motor vehicle)",
    "Suicide and intentional self-harm": "Suicide",
    "Homicide and assault": "Homicide",
    "Accidental poisoning by alcohol": "Accidental alcohol poisoning",
    "Accidental falls": "Falls",
    "Accidental drowning and submersion": "Drowning",
    "Exposure to smoke, fire and flames": "Fire",
    "Complications of pregnancy, childbirth and puerperium": "Maternal conditions",
    "Complications of pregnancy": "Maternal conditions",
}
RESIDUAL = {
    "Pulmonary heart disease and other heart diseases": "Other heart diseases (residual)",
    "Symptoms, signs, abnormal findings, ill-defined causes": "Ill-defined causes (R00-R99)",
    "Sudden and unattended death, cause unknown": "Sudden death, cause unknown",
    "Events of undetermined intent": "Events of undetermined intent",
    "Certain conditions originating in the perinatal period": "Perinatal conditions (ICD chapter)",
}


def parse_label(label: str):
    """Split an MDB label into (cause, metric)."""
    if label.startswith("Mid-year"):
        return "Population", "population"
    if label.startswith("Classification version"):
        return "ICD version", "icd_version"
    if "number of deaths" in label:
        metric = "deaths"
    elif "age-standardized" in label:
        metric = "sdr"
    elif "crude" in label:
        metric = "crude_rate"
    else:
        metric = "other"
    cause = re.split(r",\s*(?=\d|number of deaths|per 100|<|females|males)|,(?=including|as recorded)", label)[0]
    return cause.strip(), metric


def build_mdb(mdb_dir: str):
    meta = os.path.join(mdb_dir, "HFAMDB Metadata.xlsx")
    labels = pd.read_excel(meta, "Labels", header=1).iloc[:, :2]
    labels.columns = ["measure_code", "label"]
    labels = labels.dropna()
    labels[["cause", "metric"]] = labels["label"].apply(lambda s: pd.Series(parse_label(str(s))))

    keep_countries = set(CENTRAL_ASIA) | {"WHO_EURO"}
    parts = []
    for f in sorted(glob.glob(os.path.join(mdb_dir, "HFAMDB Data (table) part *.csv"))):
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
        parts.append(d[d["COUNTRY_REGION"].isin(keep_countries)])
    raw = pd.concat(parts, ignore_index=True)
    raw.columns = ["measure_code", "age_group", "sex", "country", "year", "value"]
    raw.to_csv(os.path.join(INTERIM, "mdb_extract_centralasia_raw.csv"), index=False)

    df = raw.merge(labels, on="measure_code", how="left")
    df["year"] = df["year"].astype(int)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["age_group"] = df["age_group"].fillna("TOTAL").replace("", "TOTAL")
    df["sex"] = df["sex"].str.lower().replace({"all": "both"})
    df["cause_role"] = np.where(df["cause"].isin(SPECIFIC), "specific",
                        np.where(df["cause"].isin(RESIDUAL), "residual", "aggregate"))
    df.loc[df["metric"].isin(["population", "icd_version"]), "cause_role"] = "meta"
    df["cause_short"] = df["cause"].map({**SPECIFIC, **RESIDUAL}).fillna(df["cause"])

    kgz = df[df["country"] == "KGZ"].drop(columns="country")
    kgz = kgz[["measure_code", "cause", "cause_short", "cause_role", "metric", "age_group", "sex", "year", "value", "label"]]
    kgz = kgz.sort_values(["metric", "cause", "age_group", "sex", "year"])
    kgz.to_csv(os.path.join(CLEAN, "mdb_kgz_long.csv"), index=False)

    # Central Asia panel: totals (all ages) only, deaths + SDR, both sexes and by sex
    ca = df[(df["age_group"] == "TOTAL") & df["metric"].isin(["deaths", "sdr", "population"])]
    ca = ca[["country", "cause", "cause_short", "cause_role", "metric", "sex", "year", "value"]]
    ca.to_csv(os.path.join(CLEAN, "mdb_ca_panel.csv"), index=False)

    causes = (kgz[kgz["cause_role"] != "meta"]
              .groupby(["cause", "cause_short", "cause_role"])
              .agg(first_year=("year", "min"), last_year=("year", "max"), n_measures=("measure_code", "nunique"))
              .reset_index())
    causes.to_csv(os.path.join(CLEAN, "cause_dictionary.csv"), index=False)
    return kgz, ca


def build_ghe():
    g = pd.read_csv(os.path.join(RAW, "ghe", "GHE2023_full_CentralAsia.csv"), low_memory=False)
    # drop exact duplicate columns (VAL_DEATHS_* == VAL_DTHS_*, TOTAL_YLL_COUNT == VAL_YLL_COUNT_NUMERIC)
    for dup in ["VAL_DEATHS_COUNT_NUMERIC", "VAL_DEATHS_RATE100K_NUMERIC", "TOTAL_YLL_COUNT", "DEATH_RANK_CAUSE"]:
        g = g.drop(columns=dup)
    g = g.rename(columns={
        "DIM_COUNTRY_CODE": "country", "DIM_YEAR_CODE": "year", "DIM_GHECAUSE_CODE": "cause_code",
        "DIM_GHECAUSE_TITLE": "cause", "DIM_AGEGROUP_CODE": "age_group", "DIM_SEX_CODE": "sex",
        "ATTR_POPULATION_NUMERIC": "population", "VAL_DTHS_COUNT_NUMERIC": "deaths",
        "VAL_DTHS_COUNT_LOW": "deaths_low", "VAL_DTHS_COUNT_HIGH": "deaths_high",
        "VAL_DTHS_RATE100K_NUMERIC": "crude_rate", "VAL_PROP_DTHS_PERCENT": "pct_of_deaths",
        "FLAG_LEVEL": "level", "FLAG_RANKABLE": "rankable"})
    g["sex"] = g["sex"].map({"BTSX": "both", "MLE": "male", "FMLE": "female"})
    keep = ["country", "year", "cause_code", "cause", "level", "rankable", "age_group", "sex",
            "population", "deaths", "deaths_low", "deaths_high", "crude_rate", "pct_of_deaths",
            "VAL_DALY_COUNT_NUMERIC", "VAL_YLL_COUNT_NUMERIC", "VAL_YLD_COUNT_NUMERIC"]
    g = g[keep].rename(columns={"VAL_DALY_COUNT_NUMERIC": "daly", "VAL_YLL_COUNT_NUMERIC": "yll",
                                "VAL_YLD_COUNT_NUMERIC": "yld"})
    g.to_csv(os.path.join(CLEAN, "ghe2023_ca_long.csv"), index=False)
    return g


REGION_STD = {
    "Kyrgyz Republic": ("Kyrgyz Republic", "KG"), "Batken oblast": ("Batken", "KG-B"),
    "Bishkek City": ("Bishkek city", "KG-GB"), "Chui oblast": ("Chui", "KG-C"),
    "Jalalabat oblast": ("Jalal-Abad", "KG-J"), "Naryn oblast": ("Naryn", "KG-N"),
    "Osh Ciy": ("Osh city", "KG-GO"), "Osh oblast": ("Osh", "KG-O"),
    "Talas oblast": ("Talas", "KG-T"), "Yssykkul oblast": ("Issyk-Kul", "KG-Y"),
    "Batken Region": ("Batken", "KG-B"), "Bishkek City ": ("Bishkek city", "KG-GB"),
    "Chui Region": ("Chui", "KG-C"), "Jalal-Abad Region": ("Jalal-Abad", "KG-J"),
    "Naryn Region": ("Naryn", "KG-N"), "Osh City": ("Osh city", "KG-GO"),
    "Osh Region": ("Osh", "KG-O"), "Talas Region": ("Talas", "KG-T"),
    "Issyk-Kul Region": ("Issyk-Kul", "KG-Y"),
}


def _xml_rows(path):
    # files were saved from the browser view, which prepends a line of text before <response>
    text = open(path, encoding="utf-8").read()
    root = ET.fromstring(text[text.index("<response"):])
    title = root.find("title").text.strip()
    for obj in root.find("data"):
        item_en = obj.find("title_en").text.strip()
        item_ru = obj.find("title_ru").text.strip()
        for v in obj.find("values"):
            val = v.find("value")
            yield title, item_en, item_ru, int(v.find("key").text), (float(val.text) if val.text else np.nan)


def build_statkg():
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "statkg_xml", "*.xml"))):
        rows.extend(_xml_rows(f))
    d = pd.DataFrame(rows, columns=["table", "item_en", "item_ru", "year", "deaths"])

    tot = d[d["table"] == "The number of deaths"].copy()
    tot[["region", "region_iso"]] = tot["item_en"].apply(lambda s: pd.Series(REGION_STD[s]))
    tot = tot[["region", "region_iso", "year", "deaths"]]
    tot.to_csv(os.path.join(CLEAN, "statkg_regions_total.csv"), index=False)

    c = d[d["table"] != "The number of deaths"].copy()
    c[["region", "region_iso"]] = c["table"].apply(lambda s: pd.Series(REGION_STD[s]))
    # empty cells are zero deaths: components then sum exactly to the all-cause total (verified below)
    c["value_was_empty"] = c["deaths"].isna()
    c["deaths"] = c["deaths"].fillna(0.0)
    c = c.rename(columns={"item_en": "cause_chapter", "item_ru": "cause_chapter_ru"})
    c = c[["region", "region_iso", "year", "cause_chapter", "cause_chapter_ru", "deaths", "value_was_empty"]]

    # consistency checks
    allc = c[c["cause_chapter"] == "Death from all causes"].set_index(["region", "year"])["deaths"]
    comp = c[c["cause_chapter"] != "Death from all causes"].groupby(["region", "year"])["deaths"].sum()
    assert (allc - comp).abs().max() == 0, "chapters do not sum to all-cause total"
    nat = c[c["region"] == "Kyrgyz Republic"].set_index(["cause_chapter", "year"])["deaths"]
    reg = c[c["region"] != "Kyrgyz Republic"].groupby(["cause_chapter", "year"])["deaths"].sum()
    assert (nat - reg).abs().max() == 0, "regions do not sum to national total"
    c.to_csv(os.path.join(CLEAN, "statkg_regions_long.csv"), index=False)
    return c, tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mdb", required=True, help="folder with unzipped HFA-MDB export")
    a = ap.parse_args()
    for p in (INTERIM, CLEAN):
        os.makedirs(p, exist_ok=True)
    kgz, ca = build_mdb(a.mdb)
    ghe = build_ghe()
    sk, skt = build_statkg()
    print(f"MDB KGZ rows: {len(kgz):,} | measures: {kgz.measure_code.nunique()} | years {kgz.year.min()}-{kgz.year.max()}")
    print(f"MDB Central Asia panel rows: {len(ca):,}")
    print(f"GHE 2023 rows: {len(ghe):,}")
    print(f"stat.kg rows: {len(sk):,} (regions x chapters x years); totals rows: {len(skt)}")
