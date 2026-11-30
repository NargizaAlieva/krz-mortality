"""Task 3 step 2: maps, global Moran's I and local Moran (LISA) for official NSC age-standardised
mortality (SDR) in 41 units (40 rayons + Tokmok), 2016-2025, plus an oblast-level map.

Periods (chosen so that every unit has the same territory and the same population basis):
  P1 2016-2019  pre-COVID, old population estimates, pre-reform   <- main cross-section
  C  2020-2021  COVID years
  P2 2022-2023  post-COVID, census-2022 population basis, pre-reform
  2024-2025     9 rayons changed territory in the 2024 reform -> shown in the yearly Moran series only
Outputs: tables/T3_01..T3_04, figures/F19..F22
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
CLEAN, TABLES, FIG = ROOT / "data/clean", ROOT / "tables", ROOT / "figures"
GEO2 = ROOT / "data/raw/geo_adm2/geoBoundaries-KGZ-ADM2.geojson"
SEED, NPERM = 42, 9999

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # blue 100->700
DIV_NEG, DIV_MID, DIV_POS = ["#184f95", "#3987e5", "#9ec5f4"], "#f0efec", ["#f3b3b2", "#e34948", "#a32b2b"]
LISA_COL = {"High-High": "#a32b2b", "Low-Low": "#184f95", "High-Low": "#f3b3b2", "Low-High": "#9ec5f4",
            "Not significant": "#e9e8e4"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
SRC = "Source: NSC KR Demographic Yearbooks 2016-2020 and 2021-2025 (table 2.39, SDR per 100 000, European standard); geoBoundaries ADM2 (oblasts = rayons grouped as NSC assigns them)."
PERIODS = {"P1_2016_2019": range(2016, 2020), "C_2020_2021": range(2020, 2022), "P2_2022_2023": range(2022, 2024)}


# ---------------------------------------------------------------------------------------------- geometry
def load_shapes(path, key="shapeName"):
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for f in gj["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        verts, codes = [], []
        for poly in polys:
            for ring in poly:
                ring = np.asarray(ring)
                verts += list(ring) + [ring[0]]
                codes += [MPath.MOVETO] + [MPath.LINETO] * (len(ring) - 1) + [MPath.CLOSEPOLY]
        out[f["properties"][key]] = MPath(np.asarray(verts), codes)
    return out


def draw(ax, paths, colours, edge="#ffffff", lw=0.5):
    for name, p in paths.items():
        ax.add_patch(PathPatch(p, facecolor=colours.get(name, "#ffffff"), edgecolor=edge, lw=lw))
    allv = np.vstack([p.vertices for p in paths.values()])
    ax.set_xlim(allv[:, 0].min() - 0.1, allv[:, 0].max() + 0.1)
    ax.set_ylim(allv[:, 1].min() - 0.1, allv[:, 1].max() + 0.1)
    ax.set_aspect(1 / np.cos(np.radians(41.5)))
    ax.axis("off")


def oblast_borders(units):
    """Line segments separating rayons of different oblasts, decoded from the ADM2 TopoJSON arcs.
    (The ADM1 file puts Toguz-Toro rayon inside Naryn oblast; NSC counts it in Jalal-Abad, so the oblast
    map is built from rayons, coloured by the oblast NSC assigns them to.)"""
    tj = json.loads(Path(GEO2.with_suffix(".topojson")).read_text(encoding="utf-8"))
    sc, tr = tj["transform"]["scale"], tj["transform"]["translate"]
    arcs = [np.cumsum(np.asarray(a, float), axis=0) * sc + tr for a in tj["arcs"]]
    ob = dict(zip(units.adm2_name, units.oblast))
    users = {}

    def walk(a, name):
        if isinstance(a, int):
            users.setdefault(a if a >= 0 else ~a, set()).add(name)
        else:
            for b in a:
                walk(b, name)
    for g in list(tj["objects"].values())[0]["geometries"]:
        walk(g["arcs"], g["properties"]["shapeName"])
    return [arcs[k] for k, us in users.items() if len({ob[u] for u in us}) > 1]


def finish(fig, name, src=SRC, y=0.005):
    fig.text(0.01, y, src, fontsize=6.5, color=INK2)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- statistics
def weights(units, nb):
    idx = {t: i for i, t in enumerate(units)}
    W = np.zeros((len(units), len(units)))
    for a, b in nb[["a", "b"]].itertuples(index=False):
        W[idx[a], idx[b]] = W[idx[b], idx[a]] = 1
    return W / W.sum(axis=1, keepdims=True)          # row-standardised queen contiguity


def morans_i(x, W):
    z = x - x.mean()
    return len(x) / W.sum() * (z @ W @ z) / (z @ z)


def moran_test(x, W, rng, nperm=NPERM):
    """Global Moran's I with a one-sided-in-both-directions permutation p-value (pseudo p, two-sided)."""
    I = morans_i(x, W)
    sims = np.array([morans_i(rng.permutation(x), W) for _ in range(nperm)])
    p = (min((sims >= I).sum(), (sims <= I).sum()) + 1) / (nperm + 1) * 2
    EI = -1 / (len(x) - 1)
    return dict(I=I, E_I=EI, z_perm=(I - sims.mean()) / sims.std(), p_perm=min(p, 1.0),
                sim_q025=np.quantile(sims, 0.025), sim_q975=np.quantile(sims, 0.975))


def lisa(x, W, rng, nperm=NPERM):
    """Local Moran I_i with conditional permutation (Anselin 1995)."""
    z = (x - x.mean()) / x.std()
    lag = W @ z
    Ii = z * lag
    n = len(x)
    p = np.empty(n)
    for i in range(n):
        others = np.delete(z, i)
        wi = np.delete(W[i], i)
        k = int((wi > 0).sum()); w = wi[wi > 0]
        sims = np.array([z[i] * (w @ rng.choice(others, k, replace=False)) for _ in range(nperm)])
        p[i] = (min((sims >= Ii[i]).sum(), (sims <= Ii[i]).sum()) + 1) / (nperm + 1)
    quad = np.where(z > 0, np.where(lag > 0, "High-High", "High-Low"), np.where(lag > 0, "Low-High", "Low-Low"))
    return pd.DataFrame(dict(z=z, spatial_lag_z=lag, local_I=Ii, p_pseudo=p, quadrant=quad))


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    o = np.argsort(p); n = len(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(adj, 1)
    return out


# ---------------------------------------------------------------------------------------------- main
def main():
    panel = pd.read_csv(CLEAN / "district_panel.csv")
    units = pd.read_csv(CLEAN / "district_units.csv").sort_values("territory").reset_index(drop=True)
    nb = pd.read_csv(CLEAN / "district_neighbours.csv")
    T = list(units.territory)
    W = weights(T, nb)
    sdr = panel.pivot(index="territory", columns="year", values="sdr").loc[T]
    rng = np.random.default_rng(SEED)

    # period means -------------------------------------------------------------------------------------
    per = pd.DataFrame({k: sdr[list(v)].mean(axis=1) for k, v in PERIODS.items()})
    per["covid_excess_pct"] = (per.C_2020_2021 / per.P1_2016_2019 - 1) * 100
    per["change_P2_vs_P1_pct"] = (per.P2_2022_2023 / per.P1_2016_2019 - 1) * 100
    per = per.join(units.set_index("territory")[["oblast", "adm2_name", "pop_mean_thous"]])
    per.round(2).to_csv(TABLES / "T3_01_district_sdr_periods.csv")

    # global Moran by year and period --------------------------------------------------------------------
    changed = set(panel.loc[panel.boundary_changed_2024, "territory"])
    rows = []
    for y in sdr.columns:
        r = moran_test(sdr[y].values, W, rng); r.update(series=str(y), kind="year",
                                                        note="9 rayons changed territory in 2024" if y >= 2024 else "")
        rows.append(r)
    for k in list(PERIODS) + ["covid_excess_pct", "change_P2_vs_P1_pct"]:
        r = moran_test(per[k].values, W, rng); r.update(series=k, kind="period", note=""); rows.append(r)
    # sensitivity: P1 with log-transform and k=4 nearest-neighbour weights
    r = moran_test(np.log(per.P1_2016_2019.values), W, rng); r.update(series="P1_2016_2019 (log)", kind="sensitivity", note="log SDR"); rows.append(r)
    xy = units[["lon", "lat"]].values * [np.cos(np.radians(41.5)), 1]
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2); np.fill_diagonal(d, np.inf)
    Wk = np.zeros_like(W); nn = np.argsort(d, axis=1)[:, :4]
    for i in range(len(T)): Wk[i, nn[i]] = 0.25
    r = moran_test(per.P1_2016_2019.values, Wk, rng); r.update(series="P1_2016_2019 (k=4 NN)", kind="sensitivity", note="4 nearest neighbours"); rows.append(r)
    mor = pd.DataFrame(rows)[["series", "kind", "I", "E_I", "z_perm", "p_perm", "sim_q025", "sim_q975", "note"]]
    mor.round(4).to_csv(TABLES / "T3_02_global_moran.csv", index=False)
    print(mor.round(3).to_string())

    # LISA --------------------------------------------------------------------------------------------
    lis = []
    for k in ["P1_2016_2019", "P2_2022_2023", "covid_excess_pct"]:
        L = lisa(per[k].values, W, rng)
        L["p_bh"] = bh(L.p_pseudo.values)
        L["cluster_p05"] = np.where(L.p_pseudo < 0.05, L.quadrant, "Not significant")
        L.insert(0, "series", k); L.insert(1, "territory", T); L.insert(2, "value", per[k].values)
        lis.append(L)
    lis = pd.concat(lis)
    lis.round(4).to_csv(TABLES / "T3_03_lisa_clusters.csv", index=False)
    print(lis[lis.cluster_p05 != "Not significant"][["series", "territory", "value", "cluster_p05", "p_pseudo", "p_bh"]].round(3).to_string())

    # oblast-level summary (descriptive only: 7 oblasts + 2 cities) ---------------------------------------
    s = pd.read_csv(CLEAN / "yb_sdr_territory.csv")
    top = s[s.level.isin(["country", "oblast", "city_of_republican_significance"])]
    ob = top.pivot(index="territory", columns="year", values="sdr")
    obp = pd.DataFrame({k: ob[list(v)].mean(axis=1) for k, v in PERIODS.items()})
    obp["covid_excess_pct"] = (obp.C_2020_2021 / obp.P1_2016_2019 - 1) * 100
    obp["change_P2_vs_P1_pct"] = (obp.P2_2022_2023 / obp.P1_2016_2019 - 1) * 100
    obp["sdr_2025"] = ob[2025]
    # Osh city: official SDR jumps from 856 (2023) to 1655 (2024) and 1558 (2025) while its crude death rate
    # falls (450 -> 429 -> 401 per 100 000) - implausible for an age-standardised rate; flagged, not used.
    obp["note"] = ""
    obp.loc["Osh city", "note"] = "SDR 2024-2025 implausible (doubles while crude rate falls); not used"
    obp.round(1).sort_values("P1_2016_2019").to_csv(TABLES / "T3_04_oblast_sdr_periods.csv")
    # data-quality check: share of ill-defined causes (R00-R99 class) by region, 2016-2019
    c = pd.read_csv(CLEAN / "yb_cause_rates_region.csv"); c = c[c.year.between(2016, 2019)]
    allc = c[c.cause_class_ru.str.startswith("Всего")].groupby("region").rate_per_100k.mean()
    ill = c[c.cause_class_ru.str.startswith("симптомов")].groupby("region").rate_per_100k.mean()
    pd.DataFrame({"crude_all_cause_per_100k": allc, "ill_defined_per_100k": ill,
                  "ill_defined_pct": ill / allc * 100}).round(2).sort_values("ill_defined_pct") \
        .to_csv(TABLES / "T3_15_ill_defined_share_by_region.csv")
    # spread between rayons (official values), per year
    sp = sdr.agg(["min", "median", "max"]).T
    sp["max_to_min"] = sp["max"] / sp["min"]
    sp["cv_pct"] = sdr.std() / sdr.mean() * 100
    sp.round(2).to_csv(TABLES / "T3_05_district_spread_by_year.csv")

    # ============================================================ figures
    paths2 = {ADM: p for ADM, p in load_shapes(GEO2).items()}
    name2t = dict(zip(units.adm2_name, units.territory))

    # F19 oblast map ---------------------------------------------------------------------------------
    paths_r = load_shapes(GEO2)
    rayon_ob = dict(zip(units.adm2_name, units.oblast))
    borders = oblast_borders(units)
    vals = pd.concat([obp.P1_2016_2019, obp.P2_2022_2023])
    bounds = np.array([700, 760, 820, 880, 940, 1000, 1060, 1120])
    cmap, norm = ListedColormap(SEQ), BoundaryNorm(bounds, 7)
    LAB = {"Talas": (71.9, 42.35), "Jalal-Abad": (72.1, 41.45), "Chui": (75.6, 42.55), "Naryn": (75.4, 41.35),
           "Issyk-Kul": (78.3, 41.95), "Osh": (73.6, 39.85), "Batken": (70.6, 39.85)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
    for ax, k, ttl in zip(axes, ["P1_2016_2019", "P2_2022_2023"], ["2016-2019 (pre-COVID)", "2022-2023 (post-COVID)"]):
        cols = {n: cmap(norm(obp.loc[rayon_ob[n], k])) for n in paths_r}
        for n, pth in paths_r.items():   # fill rayons in their oblast colour, edge in the same colour = dissolved
            ax.add_patch(PathPatch(pth, facecolor=cols[n], edgecolor=cols[n], lw=0.3))
        allv = np.vstack([q.vertices for q in paths_r.values()])
        ax.set_xlim(allv[:, 0].min() - 0.1, allv[:, 0].max() + 0.1); ax.set_ylim(allv[:, 1].min() - 0.1, allv[:, 1].max() + 0.1)
        ax.set_aspect(1 / np.cos(np.radians(41.5))); ax.axis("off")
        for seg in borders:
            ax.plot(seg[:, 0], seg[:, 1], color=SURF, lw=1.3, solid_capstyle="round")
        for o in LAB:
            cx, cy = LAB[o]
            ax.text(cx, cy, f"{o}\n{obp.loc[o, k]:.0f}", ha="center", va="center", fontsize=7.5,
                    color=SURF if norm(obp.loc[o, k]) >= 4 else INK)
        for city, (lo, la, dx, dy, ha) in {"Bishkek city": (74.59, 42.87, -0.2, 0.32, "right"),
                                            "Osh city": (72.80, 40.53, -0.25, 0.05, "right")}.items():
            ax.plot(lo, la, marker="o", ms=9, color=cmap(norm(obp.loc[city, k])), mec=INK, mew=1)
            ax.text(lo + dx, la + dy, f"{city.replace(' city', '')} {obp.loc[city, k]:.0f}", ha=ha,
                    fontsize=7.5, color=INK, fontweight="bold")
        ax.set_title(ttl)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation="horizontal",
                      fraction=0.05, pad=0.04, aspect=45)
    cb.set_label("Age-standardised mortality, all causes, per 100 000 (mean of years)"); cb.outline.set_visible(False)
    fig.suptitle("Oblasts and cities of republican significance: age-standardised mortality", fontweight="bold", y=1.04)
    finish(fig, "F19_oblast_sdr_map", y=-0.1)

    # F20 district maps: P1, P2, change ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.3))
    v = pd.concat([per.P1_2016_2019, per.P2_2022_2023])
    bounds = np.quantile(v, np.linspace(0, 1, 8)).round(-1); bounds[0] -= 10; bounds[-1] += 10
    norm = BoundaryNorm(bounds, 7)
    for ax, k, ttl in zip(axes[:2], ["P1_2016_2019", "P2_2022_2023"], ["SDR 2016-2019", "SDR 2022-2023"]):
        draw(ax, paths2, {n: cmap(norm(per.loc[name2t[n], k])) for n in paths2})
        ax.set_title(ttl)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:2], orientation="horizontal",
                      fraction=0.05, pad=0.03, aspect=50)
    cb.set_label("SDR per 100 000 (class breaks = septiles of both periods)"); cb.outline.set_visible(False)
    ch = per.change_P2_vs_P1_pct
    m = np.ceil(ch.abs().max() / 5) * 5
    dbounds = np.array([-m, -20, -10, -3, 3, 10, 20, m]) if m > 20 else np.linspace(-m, m, 8)
    dcols = DIV_NEG + [DIV_MID] + DIV_POS
    dnorm, dcmap = BoundaryNorm(dbounds, 7), ListedColormap(dcols)
    draw(axes[2], paths2, {n: dcmap(dnorm(ch.loc[name2t[n]])) for n in paths2})
    axes[2].set_title("Change 2022-2023 vs 2016-2019")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=dnorm, cmap=dcmap), ax=axes[2], orientation="horizontal",
                      fraction=0.05, pad=0.03, aspect=25)
    cb.set_label("% change (blue = lower mortality)"); cb.outline.set_visible(False)
    fig.suptitle("Rayon-level age-standardised mortality, all causes (40 rayons + Tokmok; Bishkek and Osh city not part of the rayon map)",
                 fontweight="bold", y=1.06)
    finish(fig, "F20_district_sdr_maps", y=-0.12)

    # F21 Moran's I by year -------------------------------------------------------------------------------
    yr = mor[mor.kind == "year"].copy(); yr["year"] = yr.series.astype(int)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(yr.year, yr.sim_q025, yr.sim_q975, color=GRID, lw=0, label="95% range under no spatial pattern (9 999 permutations)")
    ax.plot(yr.year, yr.I, color="#2a78d6", marker="o", ms=6, label="Moran's I (queen contiguity)")
    for _, r in yr.iterrows():
        ax.text(r.year, r.I + 0.035, f"p={r.p_perm:.3f}" if r.p_perm >= 0.001 else "p<0.001", ha="center", fontsize=6.8, color=INK2)
    ax.axhline(yr.E_I.iloc[0], color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.axvspan(2023.5, 2025.5, color="#f3b3b2", alpha=0.25, lw=0)
    ax.text(2024.5, ax.get_ylim()[1] * 0.98, "9 rayons\nre-bounded", ha="center", va="top", fontsize=7, color=INK2)
    ax.set_xticks(yr.year); ax.set_ylabel("Global Moran's I"); ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title("Spatial autocorrelation of rayon-level SDR, 2016-2025")
    finish(fig, "F21_moran_by_year")

    # F22 LISA maps + Moran scatter -----------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 0.9])
    for j, k, ttl in [(0, "P1_2016_2019", "LISA clusters, SDR 2016-2019"), (1, "P2_2022_2023", "LISA clusters, SDR 2022-2023")]:
        ax = fig.add_subplot(gs[j]); L = lis[lis.series == k].set_index("territory")
        draw(ax, paths2, {n: LISA_COL[L.loc[name2t[n], "cluster_p05"]] for n in paths2})
        ax.set_title(ttl)
    fig.legend(handles=[Patch(color=c, label=l) for l, c in LISA_COL.items()], loc="lower center", ncol=5,
               fontsize=7.5, bbox_to_anchor=(0.36, -0.07))
    ax = fig.add_subplot(gs[2]); L = lis[lis.series == "P1_2016_2019"]
    for q, c in LISA_COL.items():
        s_ = L[L.cluster_p05 == q]
        ax.scatter(s_.z, s_.spatial_lag_z, s=28, color=c, edgecolor=INK if q == "Not significant" else SURF, lw=0.5)
    b = np.polyfit(L.z, L.spatial_lag_z, 1)
    xx = np.linspace(L.z.min(), L.z.max(), 10); ax.plot(xx, np.polyval(b, xx), color=INK, lw=1)
    ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel("SDR 2016-2019 (z-score)"); ax.set_ylabel("Neighbours' average (z-score)")
    I1 = mor.set_index("series").loc["P1_2016_2019", "I"]
    ax.set_title(f"Moran scatterplot, 2016-2019 (I = {I1:.2f})", fontsize=9.5); ax.grid(color=GRID, lw=0.6)
    finish(fig, "F22_lisa_clusters", y=-0.1)


if __name__ == "__main__":
    main()
