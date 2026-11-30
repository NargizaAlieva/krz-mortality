"""Task 3 step 1: district-level spatial dataset (41 units = 40 rayons + Tokmok city), 2016-2025.

Inputs : data/clean/yb_sdr_territory.csv (from 08), the two yearbook workbooks, geoBoundaries ADM2.
Outputs: data/clean/district_panel.csv      unit x year: sdr, pop, rural_share, cbr, imr (all official NSC)
         data/clean/district_units.csv      unit attributes: names, oblast, area, centroid, density
         data/clean/district_neighbours.csv queen contiguity (pairs sharing a boundary arc)
Nothing is modelled or imputed here: every mortality number is the NSC's own published value.
"""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
YB = ROOT / "data" / "raw" / "statkg_yearbook"
GEO = ROOT / "data" / "raw" / "geo_adm2"
spec = importlib.util.spec_from_file_location("yb", ROOT / "scripts" / "08_parse_yearbook.py")
yb = importlib.util.module_from_spec(spec); spec.loader.exec_module(yb)

# geoBoundaries ADM2 name -> NSC territory name (NSC current names; Kara-Buura = Aitmatov district)
ADM2_TO_NSC = {
    "Ak-Suu": "Ак-Суйский район", "Ak-Talaa": "Ак-Талинский район", "Aksy": "Аксыйский район",
    "Ala-Buka": "Ала-Букинский район", "Alamudun": "Аламудунский район", "Alay": "Алайский район",
    "Aravan": "Араванский район", "At-Bashy": "Ат-Башынский район", "Bakay-Ata": "Бакай-Атинский район",
    "Batken": "Баткенский район", "Bazar-Korgon": "Базар-Коргонский район", "Chatkal": "Чаткальский район",
    "Chong-Alay": "Чон-Алайский район", "Chuy": "Чуйский район", "City of Tomok": "г. Токмок",
    "Issyk Kul": "Иссык-Кульский район", "Jayyl": "Жайылский район", "Jeti-Oguz": "Жети-Огузский район",
    "Jumgal": "Жумгальский район", "Kadamjay": "Кадамжайский район", "Kara-Buura": "Айтматовский район",
    "Kara-Kulja": "Кара-Кулжинский район", "Kara-Suu": "Кара-Сууский район", "Kemin": "Кеминский район",
    "Kochkor": "Кочкорский район", "Leilek": "Лейлекский район", "Manas": "Манасский район",
    "Moskva": "Московский район", "Naryn": "Нарынский район", "Nookat": "Ноокатский район",
    "Nooken": "Ноокенский район", "Panfilov": "Панфиловский район", "Sokuluk": "Сокулукский район",
    "Suzak": "Сузакский район", "Talas": "Таласский район", "Toguz-Toro": "Тогуз-Тороуский район",
    "Toktogul": "Токтогульский район", "Tong": "Тонский район", "Tup": "Тюпский район",
    "Uzgen": "Узгенский район", "Ysyk-Ata": "Ысык-Атинский район",
}


def canon(name):
    """Normalise a territory label so that the same rayon matches across tables and editions."""
    s = re.sub(r"\s+", " ", str(name).translate(yb.LAT2CYR).replace("\xa0", " ")).strip()
    s = re.sub(r"^г\.\s*", "г. ", s)
    s = re.sub(r"^пгт\.\s*", "пгт. ", s)
    return yb.RENAMED.get(s, s)


def find_sheet(wb, keys):
    norm = lambda t: t.strip().replace(",", ".").replace("_", ".").replace(" ", "")
    for k in keys:
        for w in wb.worksheets:
            if norm(w.title) == k:
                return w
    raise KeyError(keys)


def territory_table(ws, per_year):
    """Rows 'label, v1, v2, ...' possibly split into column blocks with the label repeated.
    Returns {canon(label): [values...]} with `per_year` values per year, in year order."""
    rows = list(ws.iter_rows(values_only=True))
    years = yb.years_row(rows)
    out = {}
    for r in rows:
        cells = list(r)
        labels = [j for j, c in enumerate(cells) if isinstance(c, str) and re.search(r"[^\W\d_]", c)]
        if not labels:
            continue
        vals = []
        for a, b in zip(labels, labels[1:] + [len(cells)]):
            if canon(cells[a]) != canon(cells[labels[0]]):
                break
            vals += [yb.num(v) for v in cells[a + 1:b] if v is not None]
        if len(vals) == per_year * len(years):
            out.setdefault(canon(cells[labels[0]]), dict(zip(years, np.reshape(vals, (len(years), per_year)))))
    return out


def load_covariates():
    recs = []
    for f, keys in [("demographic_yearbook_2016_2020.xlsx", (["1.8"], ["2.12"], ["2.26"])),
                    ("demographic_yearbook_2021_2025.xlsx", (["I.1.8", "I.1.8.1"], ["II.2.12"], ["II.2.26"]))]:
        wb = openpyxl.load_workbook(YB / f, data_only=True)
        pop = {}                                            # all, urban, rural (thous.)
        for k in keys[0]:                                   # 2021-2023 old borders, 2024-2025 post-reform
            for t, d in territory_table(find_sheet(wb, [k]), 3).items():
                pop.setdefault(t, {}).update(d)
        cbr = territory_table(find_sheet(wb, keys[1]), 1)   # births per 1000
        imr = territory_table(find_sheet(wb, keys[2]), 1)   # infant deaths per 1000 births
        for t in set(pop) | set(cbr) | set(imr):
            for y in (pop.get(t) or cbr.get(t) or imr.get(t)):
                p = pop.get(t, {}).get(y)
                recs.append(dict(territory=t, year=y,
                                 pop_thous=None if p is None else p[0],
                                 rural_share=None if p is None or not p[0] else (p[2] or 0) / p[0],
                                 cbr=cbr.get(t, {}).get(y, [None])[0], imr=imr.get(t, {}).get(y, [None])[0]))
    return pd.DataFrame(recs)


def ring_area_km2(ring, lat0):
    x = np.radians(ring[:, 0]) * 6371.0 * np.cos(np.radians(lat0))
    y = np.radians(ring[:, 1]) * 6371.0
    return 0.5 * (np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def geometry():
    gj = json.loads(Path(GEO / "geoBoundaries-KGZ-ADM2.geojson").read_text(encoding="utf-8"))
    units = []
    for f in gj["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        area, cx, cy = 0.0, 0.0, 0.0
        for poly in polys:
            for k, ring in enumerate(poly):
                ring = np.asarray(ring)
                a = abs(ring_area_km2(ring, 41.5)) * (1 if k == 0 else -1)   # holes subtract
                area += a
                cx += a * ring[:, 0].mean(); cy += a * ring[:, 1].mean()
        units.append(dict(adm2_name=f["properties"]["shapeName"], area_km2=area, lon=cx / area, lat=cy / area))
    # contiguity from TopoJSON: two units are neighbours if they share a boundary arc
    tj = json.loads(Path(GEO / "geoBoundaries-KGZ-ADM2.topojson").read_text(encoding="utf-8"))
    geoms = list(tj["objects"].values())[0]["geometries"]

    def arcs_of(a):
        if isinstance(a, int):
            return {a if a >= 0 else ~a}
        return set().union(*[arcs_of(b) for b in a]) if a else set()
    arcset = {g["properties"]["shapeName"]: arcs_of(g["arcs"]) for g in geoms}
    names = sorted(arcset)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if arcset[a] & arcset[b]]
    return pd.DataFrame(units), pd.DataFrame(pairs, columns=["a", "b"])


def main():
    units, pairs = geometry()
    assert set(units.adm2_name) == set(ADM2_TO_NSC), "unmatched ADM2 names"
    units["territory"] = units.adm2_name.map(ADM2_TO_NSC)

    sdr = pd.read_csv(CLEAN / "yb_sdr_territory.csv")
    sdr["territory"] = sdr.territory.map(canon)
    sdr = sdr[sdr.territory.isin(units.territory)]
    units = units.merge(sdr[["territory", "oblast"]].drop_duplicates(), on="territory", how="left")
    assert units.oblast.notna().all() and len(units) == 41

    cov = load_covariates()
    panel = (sdr[["territory", "year", "sdr"]]
             .merge(cov, on=["territory", "year"], how="left")
             .merge(units[["territory", "oblast", "adm2_name"]], on="territory"))
    # Kerben town repeats 2024 in 2025 - not a unit here; flag any exact repeat among units anyway
    # index-aligned (the earlier `.values` assignment mixed up row order after sorting)
    panel["sdr_repeated_value"] = panel.sort_values("year").groupby("territory").sdr.diff().eq(0)
    miss = panel[["pop_thous", "cbr", "imr"]].isna().sum()
    print("missing covariate cells:", miss.to_dict())
    assert len(panel) == 41 * 10, len(panel)

    w = panel.pivot(index="territory", columns="year", values="pop_thous")
    jump = (w[2024] / w[2023] - 1) * 100
    broken = jump[jump.abs() > 5].round(1)
    print("2024 reform: population change 2023->2024 beyond +/-5% (territory changed):", broken.to_dict())
    panel["boundary_changed_2024"] = panel.territory.isin(broken.index) & (panel.year >= 2024)
    mean_pop = panel[panel.year <= 2023].groupby("territory").pop_thous.mean()
    units["pop_mean_thous"] = units.territory.map(mean_pop)
    units["density_per_km2"] = units.pop_mean_thous * 1000 / units.area_km2
    # distance to Bishkek (great circle) as an accessibility proxy
    lon0, lat0 = np.radians(74.59), np.radians(42.87)
    lo, la = np.radians(units.lon), np.radians(units.lat)
    units["dist_bishkek_km"] = 6371 * np.arccos(np.clip(np.sin(la) * np.sin(lat0) + np.cos(la) * np.cos(lat0) * np.cos(lo - lon0), -1, 1))

    nb = pairs.assign(a=pairs.a.map(ADM2_TO_NSC), b=pairs.b.map(ADM2_TO_NSC))
    deg = pd.concat([nb.a, nb.b]).value_counts()
    assert set(deg.index) == set(units.territory), "isolated unit without neighbours"
    print(f"units {len(units)}, neighbour pairs {len(nb)}, neighbours per unit {deg.min()}-{deg.max()} (mean {deg.mean():.1f})")
    print(f"total area {units.area_km2.sum():,.0f} km2 (Kyrgyzstan ~199,950 incl. Bishkek/Osh city)")

    panel.sort_values(["territory", "year"]).to_csv(CLEAN / "district_panel.csv", index=False)
    units.to_csv(CLEAN / "district_units.csv", index=False)
    nb.to_csv(CLEAN / "district_neighbours.csv", index=False)


if __name__ == "__main__":
    main()
