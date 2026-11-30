"""Parse NSC KR Demographic Yearbook Excel annex (tables 1.4, 2.39, 4.2) into tidy CSVs.

Usage: python scripts/08_parse_yearbook.py data/raw/statkg_yearbook/<file>.xlsx [more.xlsx ...]
Outputs (data/clean/):
  yb_midyear_population.csv   region, year, sex, pop_thous         (table 1.4, mid-year resident population)
  yb_sdr_territory.csv        territory, oblast, level, year, sdr  (table 2.39, NSC age-standardised rate per 100 000)
  yb_cause_rates_region.csv   region, year, cause_class_ru, rate   (table 4.2, crude rate per 100 000)
When several yearbooks overlap, the newest edition wins for a given (key, year).
"""
import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "clean"

REGIONS = {  # normalised Russian name -> English label used elsewhere in the project
    "кыргызская республика": "Kyrgyz Republic", "баткенская область": "Batken",
    "джалал-абадская область": "Jalal-Abad", "иссык-кульская область": "Issyk-Kul",
    "нарынская область": "Naryn", "ошская область": "Osh", "таласская область": "Talas",
    "чуйская область": "Chui", "г. бишкек": "Bishkek city", "г. ош": "Osh city",
}
# territories renamed between editions -> current name
RENAMED = {"Кара-Бууринский район": "Айтматовский район",  # Talas oblast
           "г. Исфана": "г. Раззаков",                     # Batken oblast
           "г. Джалал-Абад": "г. Манас"}                   # Jalal-Abad oblast
# Latin look-alike letters appear in the source (e.g. 'Oшская', 'Hарын', 'Kаракол')
LAT2CYR = str.maketrans("AaBCcEeHKkMOoPpTXxy", "АаВСсЕеНКкМОоРрТХху")


def norm(s):
    s = str(s).translate(LAT2CYR).replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def num(v):
    """'-' in NSC tables means 'no cases' -> 0; '...'/blank means 'not available' -> None."""
    if isinstance(v, str) and v.strip() in ("-", "–"):
        return 0.0
    try:
        return float(v.replace(",", ".").replace(" ", "")) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None


def edition(wb):
    """Last year of the edition = max year header found in table 2.39."""
    ws = sheet(wb, "2.39")
    yrs = [c for r in ws.iter_rows(max_row=6, values_only=True) for c in r if isinstance(c, int)]
    return max(yrs)


def years_row(rows):
    def as_year(c):  # newer editions mark some years with a footnote: '2023 2'
        m = re.fullmatch(r"\s*((?:19|20)\d\d)(?:\s*\d)?\s*", str(c)) if c is not None else None
        return int(m.group(1)) if m else None
    for r in rows:
        ys = [as_year(c) for c in r if as_year(c)]
        if len(ys) >= 2:
            return ys
    raise ValueError("no year header")


def parse_14(ws):
    """Mid-year population: blocks of 3 columns (both, male, female) per year; region label repeated."""
    rows = list(ws.iter_rows(values_only=True))
    years = years_row(rows)
    recs = []
    for r in rows:
        cells = list(r)
        # positions of region labels within the row
        for j, c in enumerate(cells):
            if isinstance(c, str) and norm(c) in REGIONS:
                vals = [v for v in cells[j + 1:] if v is not None and not isinstance(v, str)]
                # stop at the next label
                nxt = next((k for k in range(j + 1, len(cells)) if isinstance(cells[k], str) and cells[k].strip()), len(cells))
                vals = [v for v in cells[j + 1:nxt] if v is not None]
                recs.append((norm(c), j, vals))
    # each label occurrence covers consecutive years; assign years in order of appearance per region
    out = []
    by_region = {}
    for name, j, vals in recs:
        by_region.setdefault(name, []).append((j, vals))
    for name, blocks in by_region.items():
        flat = []
        for j, vals in sorted(blocks, key=lambda b: b[0]):
            flat += vals
        # first occurrence of each region is the 'total' row (urban/rural rows have other labels)
        n = len(years) * 3
        flat = flat[:n]
        for i, y in enumerate(years):
            b, m, f = flat[3 * i:3 * i + 3]
            for sex, v in (("both", b), ("male", m), ("female", f)):
                out.append(dict(region=REGIONS[name], year=y, sex=sex, pop_thous=float(v)))
    return pd.DataFrame(out)


def parse_239(ws):
    rows = list(ws.iter_rows(values_only=True))
    years = years_row(rows)
    out, oblast = [], None
    for r in rows:
        vals = [c for c in r if c not in (None, "")]
        if len(vals) != len(years) + 1 or not isinstance(vals[0], str):
            continue
        name = norm(vals[0])
        if name in REGIONS:
            level = "country" if name == "кыргызская республика" else (
                "city_of_republican_significance" if name.startswith("г. ") else "oblast")
            oblast = REGIONS[name]
            terr = REGIONS[name]
        else:
            level = "town" if re.match(r"г\.\s*", name) else "district"
            terr = re.sub(r"\s+", " ", str(vals[0])).strip()
            terr = re.sub(r"^г\.\s*", "г. ", terr).translate(LAT2CYR)
            terr = RENAMED.get(terr, terr)
        for y, v in zip(years, vals[1:]):
            out.append(dict(territory=terr, oblast=oblast, level=level, year=y, sdr=num(v)))
    return pd.DataFrame(out)


def parse_42(ws):
    rows = list(ws.iter_rows(values_only=True))
    years = years_row(rows)
    out, region = [], None
    for r in rows:
        vals = [c for c in r if c not in (None, "")]
        if not vals or not isinstance(vals[0], str):
            continue
        name = norm(vals[0])
        if name in REGIONS and len(vals) == 1:
            region = REGIONS[name]
            continue
        if region and len(vals) == len(years) + 1:
            cause = re.sub(r"\s+", " ", vals[0]).strip()
            for y, v in zip(years, vals[1:]):
                out.append(dict(region=region, year=y, cause_class_ru=cause, rate_per_100k=num(v)))
    return pd.DataFrame(out)


def sheet(wb, key):
    """'1.4' in the 2016-2020 edition is 'I.1.4' in newer editions."""
    pat = re.compile(r"(?:[IVX]+\.)?" + re.escape(key))
    return next(w for w in wb.worksheets if pat.fullmatch(w.title.strip()))


def main(paths):
    pops, sdrs, causes = [], [], []
    for p in paths:
        wb = openpyxl.load_workbook(p, data_only=True)
        ed = edition(wb)
        for df, lst in ((parse_14(sheet(wb, "1.4")), pops), (parse_239(sheet(wb, "2.39")), sdrs),
                        (parse_42(sheet(wb, "4.2")), causes)):
            lst.append(df.assign(edition=ed, source_file=Path(p).name))
    keys = {"pop": ["region", "year", "sex"], "sdr": ["territory", "oblast", "year"],
            "cause": ["region", "year", "cause_class_ru"]}
    for name, lst, fn in (("pop", pops, "yb_midyear_population.csv"), ("sdr", sdrs, "yb_sdr_territory.csv"),
                          ("cause", causes, "yb_cause_rates_region.csv")):
        df = pd.concat(lst).sort_values("edition").drop_duplicates(keys[name], keep="last")
        df.sort_values(keys[name]).to_csv(OUT / fn, index=False)
        print(fn, len(df), "rows; years", sorted(df.year.unique()))

    # --- consistency checks -------------------------------------------------------------------
    pop = pd.read_csv(OUT / "yb_midyear_population.csv")
    b = pop[pop.sex == "both"].pivot(index="year", columns="region", values="pop_thous")
    regs = [c for c in b.columns if c != "Kyrgyz Republic"]
    gap = (b[regs].sum(axis=1) - b["Kyrgyz Republic"]).abs().max()
    assert gap < 1.0, f"regions do not sum to national population (max gap {gap})"
    sx = pop.pivot_table(index=["region", "year"], columns="sex", values="pop_thous")
    assert ((sx.male + sx.female - sx.both).abs() < 0.2).all(), "male+female != both"
    sdr = pd.read_csv(OUT / "yb_sdr_territory.csv")
    assert sdr.level.isin(["country", "oblast", "city_of_republican_significance"]).sum() == 10 * sdr.year.nunique()
    print("checks passed: regions sum to country, sexes sum to total, 10 top-level SDR rows per year")


if __name__ == "__main__":
    main(sys.argv[1:])
