"""EXP008: patterns in the reference products for the Andes ≥ 1500 m (CO / EC / PE) — paper figures and
tables.

Every source is analysed on its own (no source modifies another); years are matched (national map of year Y
vs MCD12Q1 of year Y); wetlands are analysed by polygon area.
See experiments/exp008_reference_patterns/experiment.yaml.

Steps (outputs → data/processed/exp008/{tables,figures}):
  points     zone GLanCE points + per-source groups + year-matched MCD12Q1 + Noah-MP static products
  density    point density by country and elevation band (per 1000 km² of zone)
  crosstabs  each ecosystem / land-cover source vs year-matched IGBP and Noah-MP static products;
             GLanCE grassland by elevation
  wetlands   bofedal / wetland polygons by area: size vs pixel size, what every product calls them,
             GLanCE points
  exp007     MODIS C6 rebuild figures (agreement, areas, threshold sensitivity, clear-date availability)
  stability  EXP006 'no change' points vs national editions and vs MCD12Q1
  tables     data sources and year-matching tables (LaTeX)
  export     copy figures and tables to the paper repo (figures/exp008, tables/exp008)

python scripts/exp008_reference_patterns.py all
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np

from bridge_lc.config import REPO_ROOT, load_yaml

CFG_PATH = REPO_ROOT / "experiments/exp008_reference_patterns/experiment.yaml"
COUNTRY = {"COL": "Colombia", "ECU": "Ecuador", "PER": "Peru"}

# ---------------------------------------------------------------- legends
IGBP = {
    1: "Evergreen needleleaf forest",
    2: "Evergreen broadleaf forest",
    3: "Deciduous needleleaf forest",
    4: "Deciduous broadleaf forest",
    5: "Mixed forest",
    6: "Closed shrubland",
    7: "Open shrubland",
    8: "Woody savanna",
    9: "Savanna",
    10: "Grassland",
    11: "Permanent wetland",
    12: "Cropland",
    13: "Urban",
    14: "Cropland / natural mosaic",
    15: "Snow and ice",
    16: "Barren",
    17: "Water",
    18: "Wooded tundra",
    19: "Mixed tundra",
    20: "Bare ground tundra",
}
UMD = {
    1: "Evergreen needleleaf forest",
    2: "Evergreen broadleaf forest",
    3: "Deciduous needleleaf forest",
    4: "Deciduous broadleaf forest",
    5: "Mixed forest",
    6: "Woodland",
    7: "Wooded grassland",
    8: "Closed shrubland",
    9: "Open shrubland",
    10: "Grassland",
    11: "Cropland",
    12: "Bare soil",
    13: "Urban",
}
USGS = {
    1: "Urban",
    2: "Dryland cropland and pasture",
    3: "Irrigated cropland and pasture",
    4: "Mixed dryland / irrigated cropland",
    5: "Cropland / grassland mosaic",
    6: "Cropland / woodland mosaic",
    7: "Grassland",
    8: "Shrubland",
    9: "Mixed shrubland / grassland",
    10: "Savanna",
    11: "Deciduous broadleaf forest",
    12: "Deciduous needleleaf forest",
    13: "Evergreen broadleaf forest",
    14: "Evergreen needleleaf forest",
    15: "Mixed forest",
    16: "Water",
    17: "Herbaceous wetland",
    18: "Wooded wetland",
    19: "Barren",
    20: "Herbaceous tundra",
    21: "Wooded tundra",
    22: "Mixed tundra",
    23: "Bare ground tundra",
    24: "Snow or ice",
}
# eight display classes for every legend (dataviz: ≤ 8 hues, fixed order)
FOLD = [
    "Forest",
    "Open trees (savanna)",
    "Shrubland",
    "Grassland",
    "Tundra",
    "Cropland / mosaic",
    "Wetland",
    "Other",
]
FOLD_IGBP = {
    **{k: "Forest" for k in (1, 2, 3, 4, 5)},
    6: "Shrubland",
    7: "Shrubland",
    8: "Open trees (savanna)",
    9: "Open trees (savanna)",
    10: "Grassland",
    11: "Wetland",
    12: "Cropland / mosaic",
    13: "Other",
    14: "Cropland / mosaic",
    15: "Other",
    16: "Other",
    17: "Other",
    18: "Tundra",
    19: "Tundra",
    20: "Tundra",
}
FOLD_UMD = {
    **{k: "Forest" for k in (1, 2, 3, 4, 5)},
    6: "Open trees (savanna)",
    7: "Open trees (savanna)",
    8: "Shrubland",
    9: "Shrubland",
    10: "Grassland",
    11: "Cropland / mosaic",
    12: "Other",
    13: "Other",
}
FOLD_USGS = {
    1: "Other",
    **{k: "Cropland / mosaic" for k in (2, 3, 4, 5, 6)},
    7: "Grassland",
    8: "Shrubland",
    9: "Shrubland",
    10: "Open trees (savanna)",
    **{k: "Forest" for k in (11, 12, 13, 14, 15)},
    16: "Other",
    17: "Wetland",
    18: "Wetland",
    19: "Other",
    **{k: "Tundra" for k in (20, 21, 22, 23)},
    24: "Other",
}
LEGENDS = {
    "IGBP17": (IGBP, FOLD_IGBP),
    "IGBP20": (IGBP, FOLD_IGBP),
    "UMD13": (UMD, FOLD_UMD),
    "USGS24": (USGS, FOLD_USGS),
}
NMP_LABEL = {
    "usgs30": 'USGS 24-class 30" (WPS)',
    "lis_umd": "UMD 1 km (LIS)",
    "lis_igbp": "IGBP-NCEP 1 km (LIS)",
    "modis15": 'MODIS 20-class 15" (WPS)',
    "modis30": 'MODIS 20-class 30" (WPS)',
}

# ecosystem groups shown in the figures (EXP006 group keys) and their labels
KEY_GROUPS = [
    ("paramo", "Páramo / jalca"),
    ("puna", "Puna"),
    ("wetland", "Wetland / bofedal"),
    ("pasture", "Pasture"),
    ("shrubland", "Shrubland / matorral"),
    ("agriculture", "Agriculture"),
    ("deforested_amazon", "Deforested Amazon (PE)"),
    ("forest", "Forest"),
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E6 = _load_module("exp006", REPO_ROOT / "scripts/exp006_glance_andes.py")  # group rules (no overrides used)


def load_cfg() -> dict:
    cfg = load_yaml(CFG_PATH)
    cfg["out"] = REPO_ROOT / cfg["output_dir"]
    for d in ("tables", "figures"):
        (cfg["out"] / d).mkdir(parents=True, exist_ok=True)
    cfg["root"] = Path(cfg["data_root"]).expanduser()
    cfg["G"] = load_yaml(REPO_ROOT / cfg["inputs"]["label_groups"])
    return cfg


def nmp():
    return _load_module("nmp_static", Path(load_yaml(CFG_PATH)["inputs"]["nmp_static_module"]).expanduser())


def sample_raster(path: Path, lon, lat):
    import rasterio

    with rasterio.open(path) as src:
        v = np.array([s[0] for s in src.sample(zip(lon, lat, strict=True))])
        if src.nodata is not None:
            v = np.where(v == src.nodata, -1, v)
    return v


def sample_nmp(key: str, lon, lat):
    a, lats, lons = nmp().load(key)
    j = np.clip(np.round((np.asarray(lat) - lats[0]) / (lats[1] - lats[0])).astype(int), 0, len(lats) - 1)
    i = np.clip(np.round((np.asarray(lon) - lons[0]) / (lons[1] - lons[0])).astype(int), 0, len(lons) - 1)
    v = a[j, i]
    return np.where(np.isfinite(v), v, -1).astype(int)


def modis_map(cfg: dict, layer: str, year: int) -> Path:
    return REPO_ROOT / cfg["inputs"]["modis_maps"] / f"official_{layer}_{year}.tif"


def write_tex(df, path: Path, caption: str, label: str, index: bool = True) -> None:
    """Plain LaTeX table (booktabs), regenerated from code — do not edit by hand."""
    d = df.reset_index() if index else df
    esc = lambda s: str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")  # noqa: E731
    cols = " ".join("l" if d[c].dtype == object else "r" for c in d.columns)
    lines = [
        "% AUTO-GENERATED by scripts/exp008_reference_patterns.py — do not edit.",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{adjustbox}{max width=\textwidth}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(esc(c) for c in d.columns) + r" \\",
        r"\midrule",
    ]
    for _, r in d.iterrows():
        lines.append(" & ".join(esc(f"{v:.1f}" if isinstance(v, float) else v) for v in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- points
def source_groups(g, cfg: dict):
    """One group column per national source and edition, each from that source's own rules only."""
    import pandas as pd

    G = cfg["G"]
    cols = {}
    for y in cfg["year_match"]["ECU_lc"]:
        c = f"lc{y}_l2"
        if c in g:
            cols[f"grp_ECU_lc{y}"] = g[c].map(lambda v: (G["ecu_land_cover"].get(v) or {}).get("group"))
    for y in cfg["year_match"]["COL_lc"]:
        if f"lc{y}_l1" in g:
            code = (
                g[f"lc{y}_l1"].fillna("")
                + g[f"lc{y}_l2"].fillna("").str[1:]
                + g[f"lc{y}_l3"].fillna("").str[2:]
            )
            code = code.where(~code.str.startswith("9"), None)
            cols[f"grp_COL_lc{y}"] = code.map(lambda c: E6.clc_group(c, G["col_clc"]))
    if "lc2015_label" in g:
        rules = G["per_land_cover"] + G["ecosystems"]
        cols["grp_PER_lc2015"] = g["lc2015_label"].map(lambda v: E6.eco_group(v, rules))
    for c in (
        "eco_maate_ecosistemas",
        "eco_ideam_eco_2017",
        "eco_ideam_eco_2024",
        "eco_minam_eco_2018",
        "eco_per",
    ):
        if c in g:
            cols[f"grp_{c}"] = g[c].map(lambda v: E6.eco_group(v, G["ecosystems"]))
    if "eco_ideam_paramo_cover_25k_codigo" in g:
        code = g["eco_ideam_paramo_cover_25k_codigo"].astype(str).str.replace(r"\D", "", regex=True)
        cols["grp_COL_paramo25k"] = code.where(g["eco_ideam_paramo_cover_25k_codigo"].notna()).map(
            lambda c: E6.clc_group(c, G["col_clc"]) if isinstance(c, str) else None
        )
    out = pd.DataFrame(cols, index=g.index).replace("UNMATCHED", None)
    return out


def source_year(col: str, cfg: dict) -> int | None:
    """MCD12Q1 year matched to a group column."""
    ym = cfg["year_match"]
    for key in ("ECU_lc", "COL_lc", "PER_lc"):
        pre = f"grp_{key}"
        if col.startswith(pre):
            return int(ym[key][int(col[len(pre) :])])
    name = col.replace("grp_", "")
    if name in ym:
        return int(ym[name])
    if name == "COL_paramo25k":
        return int(ym["eco_ideam_paramo_cover_25k"])
    return None  # e.g. Peru regional maps: years differ per region


def step_points(cfg: dict) -> None:
    import pandas as pd

    path = cfg["out"] / "points.parquet"
    g = pd.read_parquet(REPO_ROOT / cfg["inputs"]["points"])
    g = g.drop(columns=[c for c in ("geometry",) if c in g])
    grp = source_groups(g, cfg)
    lon, lat = g.Lon.to_numpy(), g.Lat.to_numpy()
    years = sorted({y for c in grp for y in [source_year(c, cfg)] if y} | {2018})
    igbp = {}
    for y in years:
        p = modis_map(cfg, "LC_Type1", y)
        if p.exists():
            igbp[f"igbp_{y}"] = sample_raster(p, lon, lat)
        else:
            print(f"  missing official map {y}")
    # GLanCE segment year → nearest downloaded MCD12Q1 year inside the segment if possible
    avail = sorted(int(c[5:]) for c in igbp)
    seg_year = [
        min(avail, key=lambda y, a=a, b=b: (not (a <= y <= b), abs(y - min(max(b, 2001), 2025))))
        for a, b in zip(g.Start_Year, g.End_Year, strict=True)
    ]
    g["igbp_glance_year"] = seg_year
    g["igbp_glance"] = [igbp[f"igbp_{y}"][k] for k, y in enumerate(seg_year)]
    stat = {f"nmp_{k}": sample_nmp(k, lon, lat) for k in cfg["noahmp_static"]}
    reb = {}
    for run, prefix in (("noprior", "exp007"), ("vcf", "exp007vcf"), ("vcftrees", "exp007vcftrees")):
        p = REPO_ROOT / cfg["inputs"]["modis_maps"] / f"{prefix}_LC_Type1_2018.tif"
        if p.exists():
            reb[f"rebuilt_{run}_2018"] = sample_raster(p, lon, lat)
    out = pd.concat([g, grp, pd.DataFrame({**igbp, **stat, **reb}, index=g.index)], axis=1)
    out.to_parquet(path)
    print(f"{len(out)} zone points; group columns: {list(grp.columns)}")
    print(
        f"IGBP years sampled: {list(igbp)}; "
        f"GLanCE segment years used: {pd.Series(seg_year).value_counts().to_dict()}"
    )


# ---------------------------------------------------------------- plotting helpers
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL, INK, MUTED = "#d9d8d4", "#0b0b0b", "#52514e"
FOLD_COLOR = {
    "Forest": "#008300",
    "Open trees (savanna)": "#eda100",
    "Shrubland": "#e87ba4",
    "Grassland": "#2a78d6",
    "Tundra": "#6250d6",
    "Cropland / mosaic": "#eb6834",
    "Wetland": "#1baf7a",
    "Other": NEUTRAL,
}
COUNTRY_COLOR = {"COL": PAL[0], "ECU": PAL[1], "PER": PAL[2]}


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )
    return plt


def save(fig, cfg: dict, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(cfg["out"] / "figures" / f"{name}.{ext}", dpi=200)


def band_labels(cfg: dict) -> list[str]:
    b = cfg["elevation_bands_m"]
    return [f"{b[i]}–{b[i + 1]}" if b[i + 1] < 7000 else f"≥ {b[i]}" for i in range(len(b) - 1)]


def add_band(d, cfg: dict):
    import pandas as pd

    return pd.cut(d.elev_m, cfg["elevation_bands_m"], right=False, labels=band_labels(cfg))


# ---------------------------------------------------------------- density
def zone_area_by_band(cfg: dict):
    import json

    import pandas as pd
    import rasterio

    with (
        rasterio.open(REPO_ROOT / cfg["inputs"]["zone_area"]) as z,
        rasterio.open(REPO_ROOT / cfg["inputs"]["dem"]) as d,
    ):
        zone, dem, t = z.read(1), d.read(1), z.transform
        legend = json.loads(z.tags(1)["legend"])
    lat = t.f + (np.arange(zone.shape[0]) + 0.5) * t.e
    px = (abs(t.a) * 111.32) ** 2 * np.cos(np.deg2rad(lat))[:, None] * np.ones((1, zone.shape[1]))
    b = cfg["elevation_bands_m"]
    rows = []
    for code, iso in legend.items():
        m = zone == int(code)
        for i, lab in enumerate(band_labels(cfg)):
            mm = m & (dem >= b[i]) & (dem < b[i + 1])
            rows.append({"country": iso, "band": lab, "area_km2": float(px[mm].sum())})
    return pd.DataFrame(rows)


def step_density(cfg: dict) -> None:
    import pandas as pd

    plt = style()
    p = pd.read_parquet(cfg["out"] / "points.parquet")
    p["band"] = add_band(p, cfg)
    area = zone_area_by_band(cfg)
    sets = {
        "all": p,
        "STEP": p[p.source == "STEP"],
        "Grassland (L2)": p[p.l2 == "Grassland"],
        "Herbaceous (L1)": p[p.l1 == "Herbaceous"],
    }
    rows = []
    for name, d in sets.items():
        n = d.groupby(["country", "band"], observed=False).size().rename("n").reset_index()
        n = n.merge(area, on=["country", "band"])
        n["per_1000km2"] = n.n / n.area_km2 * 1000
        rows.append(n.assign(subset=name))
    t = pd.concat(rows)
    t.to_csv(cfg["out"] / "tables" / "point_density_by_band.csv", index=False)
    piv = t[t.subset == "all"].pivot(index="band", columns="country", values="per_1000km2").round(1)
    nn = t[t.subset == "all"].pivot(index="band", columns="country", values="n")
    ar = t[t.subset == "all"].pivot(index="band", columns="country", values="area_km2").round(0)
    tab = pd.concat({"points / 1000 km²": piv, "points": nn, "zone area (km²)": ar}, axis=1)
    tab.to_csv(cfg["out"] / "tables" / "point_density_summary.csv")
    flat = tab.copy()
    flat.columns = [f"{a} {b}" for a, b in flat.columns]
    write_tex(
        flat,
        cfg["out"] / "tables" / "point_density.tex",
        "GLanCE training points in the Andean zone ($\\geq$ 1500 m) by country and elevation band.",
        "tab:point_density",
    )
    by_src = p.groupby(["country", "source"]).size().unstack(0).fillna(0).astype(int)
    by_src.to_csv(cfg["out"] / "tables" / "points_by_source.csv")
    # figure: density per band (one line per country) and zone area
    labs = band_labels(cfg)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, (iso, name) in enumerate(COUNTRY.items()):
        d = t[(t.subset == "all") & (t.country == iso)].set_index("band").reindex(labs)
        ax[0].plot(labs, d.per_1000km2, marker="o", ms=5, lw=2, color=COUNTRY_COLOR[iso], label=name)
        ax[1].bar(
            np.arange(len(labs)) + (k - 1) * 0.27, d.area_km2 / 1000, width=0.26, color=COUNTRY_COLOR[iso]
        )
        s = t[(t.subset == "STEP") & (t.country == iso)].set_index("band").reindex(labs)
        ax[2].bar(np.arange(len(labs)) + (k - 1) * 0.27, s.n, width=0.26, color=COUNTRY_COLOR[iso])
    ax[0].set_yscale("log")
    ax[0].set_ylabel("GLanCE points per 1000 km² (log)")
    ax[0].set_title("Point density", loc="left")
    ax[1].set_ylabel("zone area (1000 km²)")
    ax[1].set_title("Zone area", loc="left")
    ax[2].set_ylabel("STEP points (MODIS training)")
    ax[2].set_title("STEP sites", loc="left")
    for a in ax:
        a.set_xticks(range(len(labs)), labs, rotation=35, ha="right")
        a.set_xlabel("elevation band (m)")
        a.grid(axis="y", color="#ecebe8", lw=0.8)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.tight_layout()
    save(fig, cfg, "fig_point_density")
    plt.close(fig)
    print(tab.to_string())
    print("\npoints by source\n", by_src.to_string())


# ---------------------------------------------------------------- crosstabs
def fold(values, legend: str):
    names, f = LEGENDS[legend]
    return [f.get(int(v), "Other") if v is not None and v >= 0 else None for v in values]


def products_for(col: str, cfg: dict):
    """(product column, legend, label) compared with a group column; IGBP year-matched first."""
    y = source_year(col, cfg)
    prods = []
    if y is not None:
        prods.append((f"igbp_{y}", "IGBP17", f"MCD12Q1 {y}"))
    prods += [(f"nmp_{k}", v["legend"], NMP_LABEL[k]) for k, v in cfg["noahmp_static"].items()]
    if y == 2018:
        prods += [(f"rebuilt_{r}_2018", "IGBP17", f"Rebuild {r} 2018") for r in ("noprior", "vcftrees")]
    return prods


def step_crosstabs(cfg: dict) -> None:
    import pandas as pd

    plt = style()
    p = pd.read_parquet(cfg["out"] / "points.parquet")
    gcols = [c for c in p.columns if c.startswith("grp_")]
    rows = []
    for gc in gcols:
        for pc, leg, lab in products_for(gc, cfg):
            if pc not in p:
                continue
            d = p[[gc, pc, "country"]].dropna()
            d = d[d[pc] >= 0]
            d["fold"] = fold(d[pc], leg)
            d["cls"] = d[pc].map(lambda v, leg=leg: LEGENDS[leg][0].get(int(v), str(v)))
            for (grp, cls, fl), n in d.groupby([gc, "cls", "fold"]).size().items():
                rows.append(
                    {
                        "source": gc.replace("grp_", ""),
                        "source_year": source_year(gc, cfg),
                        "group": grp,
                        "product": lab,
                        "class": cls,
                        "fold": fl,
                        "n": int(n),
                    }
                )
    t = pd.DataFrame(rows)
    t["share"] = t.n / t.groupby(["source", "group", "product"]).n.transform("sum")
    t.to_csv(cfg["out"] / "tables" / "groups_vs_products_long.csv", index=False)
    # summary: folded shares for the key groups
    f = t.groupby(["source", "source_year", "group", "product", "fold"]).n.sum().reset_index()
    f["share"] = f.n / f.groupby(["source", "group", "product"]).n.transform("sum")
    tot = f.groupby(["source", "group", "product"]).n.sum().rename("n_points")
    wide = f.pivot_table(
        index=["source", "source_year", "group", "product"], columns="fold", values="share"
    ).fillna(0)
    wide = wide.reindex(columns=[c for c in FOLD if c in wide.columns]).mul(100).round(1)
    wide = wide.join(tot, on=["source", "group", "product"])
    wide.to_csv(cfg["out"] / "tables" / "groups_vs_products_folded.csv")

    # figure: per country, chosen sources for the key groups, one panel per product family
    picks = [  # (country, group, source column) — ecosystem maps for natural units, land cover for land use
        ("COL", "paramo", "eco_ideam_eco_2017"),
        ("COL", "pasture", "COL_lc2018"),
        ("COL", "shrubland", "COL_lc2018"),
        ("COL", "wetland", "COL_paramo25k"),
        ("ECU", "paramo", "eco_maate_ecosistemas"),
        ("ECU", "wetland", "eco_maate_ecosistemas"),
        ("ECU", "pasture", "ECU_lc2014"),
        ("ECU", "shrubland", "ECU_lc2014"),
        ("PER", "paramo", "eco_minam_eco_2018"),
        ("PER", "puna", "eco_minam_eco_2018"),
        ("PER", "wetland", "eco_minam_eco_2018"),
        ("PER", "shrubland", "eco_minam_eco_2018"),
        ("PER", "agriculture", "PER_lc2015"),
        ("PER", "deforested_amazon", "PER_lc2015"),
    ]
    gname = dict(KEY_GROUPS)
    panels = [
        "MCD12Q1 (year-matched)",
        NMP_LABEL["lis_igbp"],
        NMP_LABEL["modis15"],
        NMP_LABEL["lis_umd"],
        NMP_LABEL["usgs30"],
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(18, 0.42 * len(picks) + 1.6), sharey=True)
    ylabels = []
    for i, (iso, grp, src) in enumerate(picks):
        sub = f[(f.source == src) & (f.group == grp)]
        n = int(tot.get((src, grp, sub["product"].iloc[0]), 0)) if len(sub) else 0
        ylabels.append(f"{COUNTRY[iso]} · {gname.get(grp, grp)}  [{src.replace('eco_', '')}, n={n}]")
        for ax, pan in zip(axes, panels, strict=True):
            prod = (
                [pr for pr in sub["product"].unique() if pr.startswith("MCD12Q1")]
                if pan.startswith("MCD12Q1")
                else [pan]
            )
            s = sub[sub["product"].isin(prod)].set_index("fold").share.reindex(FOLD).fillna(0)
            left = 0.0
            for cls in FOLD:
                ax.barh(i, s[cls], left=left, color=FOLD_COLOR[cls], height=0.75, edgecolor="white", lw=0.5)
                left += s[cls]
    for ax, pan in zip(axes, panels, strict=True):
        ax.set_title(pan, loc="left", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "50", "100 %"])
    axes[0].set_yticks(range(len(picks)), ylabels, fontsize=8)
    axes[0].invert_yaxis()
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(color=FOLD_COLOR[c], label=c) for c in FOLD],
        loc="lower center",
        ncol=8,
        frameon=False,
        bbox_to_anchor=(0.55, -0.02),
    )
    fig.suptitle(
        "What each product calls the national ecosystem / land-use units (GLanCE zone points; "
        "MCD12Q1 matched to the national map year)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, cfg, "fig_ecosystems_vs_products")
    plt.close(fig)

    # GLanCE Grassland composition by elevation band, land cover and ecosystem sources side by side
    p["band"] = add_band(p, cfg)
    disp = [
        ("Páramo / jalca", ["paramo"]),
        ("Puna", ["puna"]),
        ("Wetland / bofedal", ["wetland"]),
        ("Pasture / deforested", ["pasture", "deforested_amazon"]),
        ("Agriculture", ["agriculture"]),
        ("Shrub / secondary / other herb.", ["shrubland", "secondary", "herbaceous_other"]),
        ("Forest / dry forest / plantation", ["forest", "dry_forest", "plantation"]),
        ("Bare / snow / water / urban", ["bare", "snow_ice", "water", "urban"]),
    ]
    dmap = {k: lab for lab, ks in disp for k in ks}
    dcol = dict(zip([d[0] for d in disp], PAL[:7] + [NEUTRAL], strict=True))
    disp = disp + [("No national map", [])]
    dcol["No national map"] = "#ffffff"
    combos = [
        ("PER", "PER_lc2015", "land cover 2015"),
        ("PER", "eco_minam_eco_2018", "ecosystems 2018"),
        ("ECU", "ECU_lc2014", "land cover 2014"),
        ("ECU", "eco_maate_ecosistemas", "ecosystems"),
        ("COL", "COL_lc2018", "land cover 2018"),
        ("COL", "eco_ideam_eco_2017", "ecosystems 2017"),
    ]
    gr = p[p.l2 == "Grassland"]
    labs = band_labels(cfg)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    trows = []
    for ax, (iso, src, lab) in zip(axes.ravel(), combos, strict=True):
        d = gr[gr.country == iso]
        grp = d["grp_" + src].map(dmap).fillna("No national map")
        ct = pd.crosstab(d.band, grp).reindex(labs).fillna(0)
        n = ct.sum(1)
        sh = ct.div(n.replace(0, np.nan), axis=0)
        left = np.zeros(len(labs))
        for name, _ in disp:
            v = sh.get(name, pd.Series(0, index=labs)).fillna(0).to_numpy()
            edge = "#c9c8c3" if name == "No national map" else "white"
            ax.barh(range(len(labs)), v, left=left, color=dcol[name], height=0.75, edgecolor=edge, lw=0.5)
            left += v
        for k, nv in enumerate(n):
            ax.text(1.01, k, f"n={int(nv)}", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(range(len(labs)), labs)
        ax.set_title(f"{COUNTRY[iso]} · {lab}", loc="left", fontsize=10)
        ax.set_xlim(0, 1)
        trows.append(sh.mul(100).round(1).assign(n=n, country=iso, source=src))
    for ax in axes[-1]:
        ax.set_xlabel("share of GLanCE Grassland points")
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(facecolor=dcol[d[0]], edgecolor="#c9c8c3", label=d[0]) for d in disp],
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.suptitle(
        "GLanCE 'Grassland' points by elevation band: national land cover vs national ecosystem map "
        "(each source on its own)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, cfg, "fig_glance_grassland_by_elevation")
    plt.close(fig)
    pd.concat(trows).to_csv(cfg["out"] / "tables" / "glance_grassland_by_elevation_per_source.csv")
    print(
        wide.loc[wide.index.get_level_values("group").isin([g for g, _ in KEY_GROUPS])].head(60).to_string()
    )


# ---------------------------------------------------------------- wetlands (by polygon area)
WET_CONTEXT = {  # national layers sampled at each wetland polygon (nearest edition to the wetland layer year)
    "PER": [
        (
            "lc",
            "Peru/LandCover_Ecosystems/MINAM_cobertura_vegetal_2015/geodata/CobVeg_180615.shp",
            "CobVeg2013",
            2015,
        ),
        (
            "eco",
            "Peru/LandCover_Ecosystems/MINAM_Mapa_Nacional_Ecosistemas_2018/geodata/MAPA_NACIONAL_DE_ECOSISTEMAS_20-12-2018.shp",
            "ECO_DETALL",
            2018,
        ),
    ],
    "ECU_eco": [
        (
            "lc",
            "Ecuador/LandCover_Ecosystems/MAATE_cobertura_vegetal_2014/geodata/v_ff010_cobertura_vegetal_2014_aPolygon.shp",
            "cobertura1",  # level 2 in the 2014 edition
            2014,
        )
    ],
    "ECU_ramsar": [
        (
            "lc",
            "Ecuador/LandCover_Ecosystems/MAATE_cobertura_vegetal_2018/geodata/v_ff010_cobertura_vegetal_2018_aPolygon.shp",
            "cobertura0",  # level 2 in the 2018 edition
            2018,
        ),
        (
            "eco",
            "Ecuador/LandCover_Ecosystems/MAATE_ecosistemas/geodata/v_ge000_ecosistema_aPolygon.shp",
            "ecosistema",
            2013,
        ),
    ],
    "COL_clc": [
        (
            "eco",
            "Colombia/LandCover_Ecosystems/Ecosistemas_100K_2017_V2.1/geodata/E_ECCMC_Ver21_100K.shp",
            "ECOS_GENER",
            2017,
        )
    ],
    "COL_paramo25k": [
        (
            "lc",
            "Colombia/LandCover_Ecosystems/CLC_landcover_100K_2010_2012/geodata/Cobertura_tierra_2010_2012.shp",
            "LEYENDA3N",
            2011,
        ),
        (
            "eco",
            "Colombia/LandCover_Ecosystems/Ecosistemas_100K_2017_V2.1/geodata/E_ECCMC_Ver21_100K.shp",
            "ECOS_GENER",
            2017,
        ),
    ],
}
COUNTRY_OF = {"PER": "PER", "ECU_eco": "ECU", "ECU_ramsar": "ECU", "COL_clc": "COL", "COL_paramo25k": "COL"}


def read_wetland_layer(cfg: dict, key: str, w: dict, bbox):
    import geopandas as gpd
    import pyogrio

    path = cfg["root"] / w["path"]
    layer = E6.polygon_layer(path)
    info = pyogrio.read_info(path, layer=layer)
    cols = [c for c in (w.get("label"), w.get("code")) if c]
    bb = (
        gpd.GeoSeries.from_xy([bbox[0], bbox[2]], [bbox[1], bbox[3]], crs=4326)
        .to_crs(info["crs"])
        .total_bounds
    )
    g = pyogrio.read_dataframe(path, layer=layer, columns=cols, bbox=tuple(bb))
    if "keep_contains" in w:
        lab = g[w["label"]].map(E6.E3.norm)
        g = g[lab.map(lambda v: any(k in v for k in w["keep_contains"]))]
    if "keep_code_prefix" in w:
        code = g[w["code"]].astype(str).str.replace(r"\D", "", regex=True)
        g = g[code.str.startswith(tuple(w["keep_code_prefix"]))]
    return g[g.geometry.notna()]


def step_wetlands(cfg: dict) -> None:
    import geopandas as gpd
    import pandas as pd

    plt = style()
    zone_bbox = {
        "PER": (-81.4, -18.4, -68.6, 0.0),
        "ECU": (-81.1, -5.1, -75.1, 1.5),
        "COL": (-79.1, -4.3, -66.8, 12.6),
    }
    pts = pd.read_parquet(cfg["out"] / "points.parquet")
    gpts = gpd.GeoDataFrame(
        pts[["Lon", "Lat", "l1", "l2", "source", "country"]],
        geometry=gpd.points_from_xy(pts.Lon, pts.Lat),
        crs=4326,
    )
    px = cfg["wetlands"]["pixel_areas_ha"]
    polys_all, shares = [], []
    for key, w in cfg["wetlands"].items():
        if key == "pixel_areas_ha":
            continue
        iso = COUNTRY_OF[key]
        g = read_wetland_layer(cfg, key, w, zone_bbox[iso])
        rp = g.representative_point().to_crs(4326)
        d = gpd.GeoDataFrame(
            {"area_ha": g.to_crs(6933).area.to_numpy() / 1e4}, geometry=rp.to_numpy(), crs=4326, index=g.index
        )
        d["elev_m"] = sample_raster(REPO_ROOT / cfg["inputs"]["dem"], d.geometry.x, d.geometry.y)
        d = d[d.elev_m >= 1500].copy()
        poly = g.loc[d.index].to_crs(4326)
        lon, lat = d.geometry.x.to_numpy(), d.geometry.y.to_numpy()
        prods = {}
        if w.get("year"):
            y = max(2001, int(w["year"]))
            for lay in ("LC_Type1", "LC_Prop3"):
                if modis_map(cfg, lay, y).exists():
                    prods[f"MCD12Q1 {y} {'IGBP' if lay == 'LC_Type1' else 'LCCS3'}"] = (
                        sample_raster(modis_map(cfg, lay, y), lon, lat),
                        "IGBP17" if lay == "LC_Type1" else None,
                    )
        for k, v in cfg["noahmp_static"].items():
            prods[NMP_LABEL[k]] = (sample_nmp(k, lon, lat), v["legend"])
        for kind, rel, field, yr in WET_CONTEXT.get(key, []):
            path = cfg["root"] / rel
            if field is None:  # MAATE land cover: level-2 field differs per edition
                import pyogrio

                fields = [
                    f for f in pyogrio.read_info(path)["fields"] if f not in ("area_super", "are", "objectid")
                ]
                a = E6.join_layer(path, d, fields)
                _, l2f = E6.E3.land_cover_levels(a.dropna(how="all").assign(geometry=None))
                vals = a[l2f].map(E6.E3.norm)
            else:
                vals = E6.join_layer(path, d, [field])[field].map(E6.E3.norm)
            d[f"{kind}_{yr}"] = vals.to_numpy()
        for name, (v, _leg) in prods.items():
            d[name] = v
        # GLanCE points inside / within 500 m
        inside = gpd.sjoin(gpts, poly[["geometry"]], predicate="within", how="inner")
        near = gpd.sjoin_nearest(
            gpts.to_crs(6933), poly[["geometry"]].to_crs(6933), max_distance=500, how="inner"
        )
        d["layer"] = w["name"]
        d["country"] = iso
        polys_all.append(d.drop(columns="geometry").assign(lon=lon, lat=lat))
        # area-weighted shares per product (folded) and size distribution
        A = d.area_ha.sum()
        for name, (v, leg) in prods.items():
            if leg is None:
                lab = (
                    pd.Series(v)
                    .map(
                        {
                            27: "Woody wetland",
                            50: "Herbaceous wetland",
                            30: "Grassland",
                            10: "Dense forest",
                            20: "Open forest",
                            40: "Shrubland",
                            51: "Tundra",
                            1: "Barren",
                            2: "Snow / ice",
                            3: "Water",
                        }
                    )
                    .fillna("Other")
                    .to_numpy()
                )
                fl = lab
            else:
                fl = np.array(fold(v, leg), dtype=object)
            s = pd.Series(d.area_ha.to_numpy()).groupby(fl).sum() / A
            for cls, sh in s.items():
                shares.append(
                    {"layer": w["name"], "country": iso, "product": name, "class": cls, "area_share": sh}
                )
        for kind in [c for c in d.columns if c.startswith(("lc_", "eco_"))]:
            s = d.groupby(kind).area_ha.sum().sort_values(ascending=False) / A
            for cls, sh in s.head(8).items():
                shares.append(
                    {
                        "layer": w["name"],
                        "country": iso,
                        "product": f"national {kind}",
                        "class": cls,
                        "area_share": sh,
                    }
                )
        print(
            f"{w['name']}: {len(d)} polygons ≥ 1500 m, {A:,.0f} ha; "
            f"< {px['modis_500m']} ha: {(d.area_ha < px['modis_500m']).mean():.0%} of polygons, "
            f"{d.area_ha[d.area_ha < px['modis_500m']].sum() / A:.0%} of area; "
            f"GLanCE points inside {len(inside)}, "
            f"≤ 500 m {len(near)} ({inside.l2.value_counts().head(3).to_dict()})",
            flush=True,
        )
        shares.append(
            {
                "layer": w["name"],
                "country": iso,
                "product": "GLanCE points",
                "class": "inside",
                "area_share": len(inside),
            }
        )
        shares.append(
            {
                "layer": w["name"],
                "country": iso,
                "product": "GLanCE points",
                "class": "within 500 m",
                "area_share": len(near),
            }
        )
    P = pd.concat(polys_all, ignore_index=True)
    P.to_parquet(cfg["out"] / "wetland_polygons.parquet")
    S = pd.DataFrame(shares)
    S.to_csv(cfg["out"] / "tables" / "wetlands_area_shares.csv", index=False)
    size = (
        P.groupby("layer")
        .apply(
            lambda d: pd.Series(
                {
                    "polygons": len(d),
                    "area_ha": d.area_ha.sum(),
                    "median_ha": d.area_ha.median(),
                    f"% polygons < {px['modis_500m']} ha": (d.area_ha < px["modis_500m"]).mean() * 100,
                    f"% area in polygons < {px['modis_500m']} ha": d.area_ha[
                        d.area_ha < px["modis_500m"]
                    ].sum()
                    / d.area_ha.sum()
                    * 100,
                    f"% area in polygons < {px['noahmp_1km']} ha": d.area_ha[
                        d.area_ha < px["noahmp_1km"]
                    ].sum()
                    / d.area_ha.sum()
                    * 100,
                }
            ),
            include_groups=False,
        )
        .round(1)
    )
    size.to_csv(cfg["out"] / "tables" / "wetlands_size.csv")
    write_tex(
        size,
        cfg["out"] / "tables" / "wetlands_size.tex",
        "Wetland / bofedal polygons in the Andean zone ($\\geq$ 1500 m): size relative to MODIS (500 m, "
        "$\\approx$ 21.5 ha) and Noah-MP (1 km, 100 ha) pixels.",
        "tab:wetland_size",
    )
    # figure: (a) cumulative area by polygon size, (b) what each product calls the wetland area
    fig = plt.figure(figsize=(16, 6.5))
    ax0 = fig.add_axes([0.04, 0.12, 0.25, 0.78])
    for k, (lay, d) in enumerate(P.groupby("layer")):
        a = np.sort(d.area_ha.to_numpy())
        ax0.plot(a, np.cumsum(a) / a.sum(), lw=2, color=PAL[k % 8], label=f"{lay} (n={len(a):,})")
    for v, t, yy in ((px["modis_500m"], "MODIS 500 m pixel", 0.92), (px["noahmp_1km"], "1 km cell", 0.84)):
        ax0.axvline(v, color=MUTED, ls="--", lw=1)
        ax0.text(v * 1.15, yy, t, color=MUTED, fontsize=8)
    ax0.set_xscale("log")
    ax0.set_xlim(0.01, 3e5)  # slivers < 0.01 ha are digitising artefacts
    ax0.set_xlabel("polygon area (ha, log)")
    ax0.set_ylabel("cumulative share of wetland area")
    ax0.set_title("Size of wetland polygons", loc="left")
    ax0.legend(frameon=False, fontsize=7, loc="upper left")
    ax1 = fig.add_axes([0.42, 0.12, 0.56, 0.78])
    prod_order = [
        p for p in S["product"].unique() if not p.startswith(("national", "GLanCE")) and "LCCS3" not in p
    ]
    rows = [
        (lay, pr)
        for lay in P.layer.unique()
        for pr in prod_order
        if ((S.layer == lay) & (S["product"] == pr)).any()
    ]
    for i, (lay, pr) in enumerate(rows):
        s = S[(S.layer == lay) & (S["product"] == pr)].set_index("class").area_share.reindex(FOLD).fillna(0)
        left = 0.0
        for cls in FOLD:
            ax1.barh(i, s[cls], left=left, color=FOLD_COLOR[cls], height=0.75, edgecolor="white", lw=0.4)
            left += s[cls]
    ax1.set_yticks(range(len(rows)), [f"{lay} · {pr}" for lay, pr in rows], fontsize=7)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("share of wetland polygon area")
    ax1.set_title("What each product calls the wetland area", loc="left")
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(color=FOLD_COLOR[c], label=c) for c in FOLD],
        loc="lower center",
        ncol=8,
        frameon=False,
        bbox_to_anchor=(0.7, -0.02),
    )
    save(fig, cfg, "fig_wetlands_size_and_products")
    plt.close(fig)
    print(size.to_string())


# ---------------------------------------------------------------- EXP007 figures
def step_exp007(cfg: dict) -> None:
    import glob

    import pandas as pd
    import rasterio

    plt = style()
    e7 = REPO_ROOT / cfg["inputs"]["exp007"]
    mdir = REPO_ROOT / cfg["inputs"]["modis_maps"]
    # (a) agreement by year for each run + official year-to-year baseline
    rows = []
    for run in ("noprior", "vcf", "vcftrees"):
        f = e7 / "compare" / run / "agreement_by_year.csv"
        if f.exists():
            d = pd.read_csv(f)
            rows.append(d[d.layer == "LC_Type1"].assign(run=run))
    agr = pd.concat(rows)
    base = []
    rd = lambda y: rasterio.open(mdir / f"official_LC_Type1_{y}.tif").read(1)  # noqa: E731
    for y in range(2016, 2021):
        a, b = rd(y - 1), rd(y)
        ok = (a != 255) & (b != 255)
        base.append({"year": y, "agreement": float((a[ok] == b[ok]).mean())})
    base = pd.DataFrame(base)
    # (b) IGBP area 2018 official vs runs
    areas = {}
    off = rd(2018)
    ok = off != 255
    areas["Official MCD12Q1"] = pd.Series(off[ok]).value_counts(normalize=True)
    for run, pre in (
        ("Rebuild, no prior", "exp007"),
        ("Rebuild, VCF prior", "exp007vcf"),
        ("Rebuild, VCF tree labels", "exp007vcftrees"),
    ):
        r = rasterio.open(mdir / f"{pre}_LC_Type1_2018.tif").read(1)
        areas[run] = pd.Series(r[ok & (r != 255)]).value_counts(normalize=True)
    A = pd.DataFrame(areas).fillna(0).mul(100)
    A.index = A.index.map(lambda k: IGBP.get(int(k), str(k)))
    A = A.sort_values("Official MCD12Q1", ascending=False)
    A.round(2).to_csv(cfg["out"] / "tables" / "exp007_igbp_area_2018.csv")
    write_tex(
        A.round(1).head(12),
        cfg["out"] / "tables" / "exp007_igbp_area_2018.tex",
        "IGBP class areas (\\% of the Andean zone, 2018): official MCD12Q1 and the rebuilt C6 algorithm.",
        "tab:exp007_area",
    )
    # (c) threshold sensitivity at the GLanCE points (year 2018 sources, each on its own)
    p = pd.read_parquet(cfg["out"] / "points.parquet")
    sel = [
        ("Páramo (PE, ecosystems 2018)", "grp_eco_minam_eco_2018", "paramo"),
        ("Puna (PE, ecosystems 2018)", "grp_eco_minam_eco_2018", "puna"),
        ("Páramo (EC, land cover 2018)", "grp_ECU_lc2018", "paramo"),
        ("Pasture (CO, land cover 2018)", "grp_COL_lc2018", "pasture"),
        ("Shrubland (PE, ecosystems 2018)", "grp_eco_minam_eco_2018", "shrubland"),
    ]
    prods = [
        ("Official 2018", "igbp_2018"),
        ("Rebuild, no prior", "rebuilt_noprior_2018"),
        ("Rebuild, VCF tree labels", "rebuilt_vcftrees_2018"),
    ]
    trows = []
    for lab, col, grp in sel:
        d = p[p[col] == grp]
        for plab, pc in prods:
            v = d[pc][d[pc] >= 0]
            f = pd.Series(fold(v, "IGBP17")).value_counts(normalize=True)
            trows.append({"unit": lab, "product": plab, "n": len(v), **{c: f.get(c, 0) for c in FOLD}})
    T = pd.DataFrame(trows)
    T.to_csv(cfg["out"] / "tables" / "exp007_threshold_sensitivity.csv", index=False)
    # (d) clear NBAR dates vs elevation and official class (2018)
    zone_f = sorted(glob.glob(str(e7 / "zone_features" / "2018" / "*.npz")))
    nv = np.full(off.shape, -1, np.int16)
    for f in zone_f:
        z = np.load(f)
        nv[z["row"], z["col"]] = z["n_valid"]
    with rasterio.open(mdir / "official_LC_Type1_2018.tif") as src:
        H, W = src.shape
        t = src.transform
    rows_, cols_ = np.nonzero(nv >= 0)
    lon = t.c + (cols_ + 0.5) * t.a
    lat = t.f + (rows_ + 0.5) * t.e
    elev = sample_raster(REPO_ROOT / cfg["inputs"]["dem"], lon, lat)
    C = pd.DataFrame({"n_valid": nv[rows_, cols_], "elev": elev, "igbp": off[rows_, cols_]})
    C["band"] = pd.cut(C.elev, cfg["elevation_bands_m"], right=False, labels=band_labels(cfg))
    C["fold"] = fold(C.igbp.where(C.igbp != 255, -1), "IGBP17")
    grpd = C.groupby(["band", "fold"], observed=True).n_valid
    cl = grpd.median().where(grpd.size() >= 200).unstack()  # bands with < 200 pixels of a class left out
    cl.to_csv(cfg["out"] / "tables" / "exp007_clear_dates_by_band_class.csv")
    # figure
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6), gridspec_kw={"width_ratios": [1, 1.3, 1.6, 1.1]})
    rc = {
        "noprior": (PAL[0], "Rebuild, no prior"),
        "vcf": (PAL[6], "Rebuild, VCF prior"),
        "vcftrees": (PAL[1], "Rebuild, VCF tree labels"),
    }
    for run, d in agr.groupby("run"):
        ax[0].plot(d.year, d.agreement, marker="o", lw=2, color=rc[run][0], label=rc[run][1])
    ax[0].plot(
        base.year, base.agreement, marker="s", lw=2, ls="--", color=MUTED, label="Official vs previous year"
    )
    ax[0].set_ylim(0.5, 1)
    ax[0].set_ylabel("pixel agreement with official IGBP")
    ax[0].set_title("(a) Agreement", loc="left")
    ax[0].legend(frameon=False, fontsize=7)
    top = A.head(9)
    yy = np.arange(len(top))
    for k, c in enumerate(top.columns):
        ax[1].barh(
            yy + (k - 1.5) * 0.2, top[c], height=0.19, color=[NEUTRAL, PAL[0], PAL[6], PAL[1]][k], label=c
        )
    ax[1].set_yticks(yy, top.index, fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("% of zone (2018)")
    ax[1].set_title("(b) IGBP class area", loc="left")
    ax[1].legend(frameon=False, fontsize=7, loc="lower right")
    lab_rows = [(u, pr) for u in T.unit.unique() for pr in T["product"].unique()]
    for i, (u, pr) in enumerate(lab_rows):
        r = T[(T.unit == u) & (T["product"] == pr)].iloc[0]
        left = 0.0
        for c in FOLD:
            ax[2].barh(i, r[c], left=left, color=FOLD_COLOR[c], height=0.75, edgecolor="white", lw=0.4)
            left += r[c]
    ax[2].set_yticks(range(len(lab_rows)), [f"{u} · {p_}" for u, p_ in lab_rows], fontsize=7)
    ax[2].invert_yaxis()
    ax[2].set_xlim(0, 1)
    ax[2].set_title("(c) Same units, different tree-cover definitions", loc="left")
    from matplotlib.patches import Patch

    ax[2].legend(
        handles=[Patch(color=FOLD_COLOR[c], label=c) for c in FOLD],
        frameon=False,
        fontsize=6,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.32),
    )
    for c in ["Forest", "Open trees (savanna)", "Grassland", "Shrubland"]:
        if c in cl:
            ax[3].plot(cl.index.astype(str), cl[c], marker="o", lw=2, color=FOLD_COLOR[c], label=c)
    ax[3].set_ylabel("median clear NBAR dates (of 73), 2018")
    ax[3].set_title("(d) Data availability", loc="left")
    ax[3].tick_params(axis="x", rotation=35)
    ax[3].legend(frameon=False, fontsize=7)
    for a in ax:
        a.grid(axis="x" if a in (ax[1], ax[2]) else "y", color="#ecebe8", lw=0.8)
    fig.tight_layout()
    save(fig, cfg, "fig_exp007_modis_rebuild")
    plt.close(fig)
    rec = pd.read_csv(e7 / "cv_recall_by_class.csv")
    rec.to_csv(cfg["out"] / "tables" / "exp007_cv_recall.csv", index=False)
    write_tex(
        rec[rec.recall < 0.5].set_index(["node", "class"]),
        cfg["out"] / "tables" / "exp007_cv_recall_low.tex",
        "Rebuilt MODIS C6 hierarchy: classes with spatial-CV recall below 0.5 "
        "(10$^\\circ$ blocks, global STEP sites).",
        "tab:exp007_recall",
    )
    print(A.round(1).head(10).to_string())
    print(T.round(2).to_string(index=False))
    print(cl.round(0).to_string())


# ---------------------------------------------------------------- stability
def step_stability(cfg: dict) -> None:
    import pandas as pd

    plt = style()
    e6 = REPO_ROOT / "data/processed/exp006"
    byc = pd.read_csv(e6 / "stability_by_glance_class.csv")
    noise = pd.read_csv(e6 / "map_noise_consecutive_editions.csv")
    # independent check: are 'no change' points stable in MCD12Q1 over the same years?
    p = pd.read_parquet(cfg["out"] / "points.parquet")
    p = p[~p.Change]
    yrs = sorted(int(c[5:]) for c in p.columns if c.startswith("igbp_") and c[5:].isdigit())
    rows = []
    for (iso, l1), d in p.groupby(["country", "l1"]):
        seq = np.stack([d[f"igbp_{y}"].to_numpy() for y in yrs], 1)
        inseg = np.array(
            [[(a <= y <= b) for y in yrs] for a, b in zip(d.Start_Year, d.End_Year, strict=True)]
        )
        stable = [
            len(set(s[m & (s >= 0)])) == 1
            for s, m in zip(seq, inseg, strict=True)
            if (m & (s >= 0)).sum() >= 2
        ]
        if stable:
            rows.append({"country": iso, "l1": l1, "n": len(stable), "stable_modis": float(np.mean(stable))})
    mod = pd.DataFrame(rows)
    st = byc.merge(mod, on=["country", "l1"], how="outer")
    st.to_csv(cfg["out"] / "tables" / "stability_national_vs_modis.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    cls = ["Trees", "Herbaceous", "Shrub", "Water"]
    x = np.arange(len(cls))
    for k, iso in enumerate(["COL", "ECU", "PER"]):
        d = st[st.country == iso].set_index("l1").reindex(cls)
        if iso != "PER":
            ax[0].bar(
                x + (k - 1) * 0.27,
                d.stable_harmonised,
                width=0.26,
                color=COUNTRY_COLOR[iso],
                label=f"{COUNTRY[iso]} · national editions",
            )
        ax[0].scatter(
            x + (k - 1) * 0.27,
            d.stable_modis,
            marker="D",
            s=30,
            color=INK,
            zorder=3,
            label="MCD12Q1 same years" if k == 0 else None,
        )
    ax[0].set_xticks(x, cls)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("share of 'no change' points with a constant class")
    ax[0].set_title("(a) GLanCE 'no change' points: are they stable?", loc="left")
    from matplotlib.patches import Patch

    h, l_ = ax[0].get_legend_handles_labels()
    h.append(
        Patch(facecolor="white", edgecolor="white", label="(third diamond per class: Peru, MCD12Q1 only —")
    )
    h.append(Patch(facecolor="white", edgecolor="white", label=" no multi-year national land cover)"))
    ax[0].legend(handles=h, frameon=False, fontsize=7)
    for iso, d in noise.groupby("country"):
        ax[1].plot(
            [f"{a}–{b}" for a, b in zip(d["from"], d["to"], strict=True)],
            d.disagree_share * 100,
            marker="o",
            lw=2,
            color=COUNTRY_COLOR[iso],
            label=COUNTRY[iso],
        )
    ax[1].set_ylabel("% of points whose class differs")
    ax[1].set_title("(b) Consecutive national editions disagree (all points)", loc="left")
    ax[1].tick_params(axis="x", rotation=35)
    ax[1].legend(frameon=False)
    for a in ax:
        a.grid(axis="y", color="#ecebe8", lw=0.8)
    fig.tight_layout()
    save(fig, cfg, "fig_stability")
    plt.close(fig)
    print(st.round(3).to_string(index=False))


# ---------------------------------------------------------------- tables / export
def step_tables(cfg: dict) -> None:
    import pandas as pd

    rows = [
        (
            "GLanCE training points",
            "global",
            "1984–2020 (segments)",
            "30 m points",
            "GLanCE 7/13 classes",
            "Stanimirova et al. 2023",
        ),
        (
            "MCD12Q1 C6.1",
            "global",
            "2001–2025 (annual)",
            "500 m",
            "IGBP 17 + LCCS1–3",
            "Sulla-Menashe et al. 2019",
        ),
        (
            "WPS MODIS 20-class",
            "global",
            "TODO verify",
            "15″ / 30″",
            "modified IGBP 20",
            "WRF/WPS static data",
        ),
        (
            "LIS IGBP-NCEP",
            "global",
            "~2001 (early BU MODIS)",
            "1 km",
            "modified IGBP 20",
            "Friedl et al. 2002; LIS",
        ),
        ("LIS UMD", "global", "1992–93 (AVHRR)", "1 km", "UMD 13", "Hansen et al. 2000 (TODO verify)"),
        ("USGS GLCC (WPS)", "global", "1992–93 (AVHRR)", "30″", "USGS 24", "TODO verify"),
        (
            "IDEAM CORINE Land Cover",
            "Colombia",
            "2000–02, 2005–09, 2010–12, 2018, 2022",
            "1:100k",
            "CLC (Colombia)",
            "IDEAM",
        ),
        ("IDEAM ecosystems", "Colombia", "2017, 2024", "1:100k", "ecosystems", "IDEAM"),
        ("IDEAM páramo cover", "Colombia", "2010–12", "1:25k", "CLC", "IDEAM"),
        (
            "MAATE cobertura vegetal",
            "Ecuador",
            "2000, 2008, 2014, 2016, 2018, 2020, 2022, 2024",
            "1:100k",
            "MAATE levels 1–2",
            "MAATE",
        ),
        ("MAATE ecosistemas", "Ecuador", "2013 (TODO verify)", "1:100k", "91 ecosystems", "MAATE"),
        ("MAATE Ramsar sites", "Ecuador", "—", "vector", "—", "MAATE"),
        ("MINAM cobertura vegetal", "Peru", "2015", "1:100k", "MINAM", "MINAM"),
        ("MINAM ecosistemas (R.M. 440-2018)", "Peru", "2018", "1:100k", "MINAM ecosystems", "MINAM"),
        ("Regional ecosystem maps (11)", "Peru", "various", "vector", "MINAM legend", "regional governments"),
        (
            "Inventario Nacional de Bofedales",
            "Peru",
            "2023 (imagery 2021)",
            "Sentinel-1/2",
            "bofedal",
            "INAIGEM 2024",
        ),
        ("Copernicus DEM GLO-90", "global", "—", "90 m", "elevation", "Copernicus"),
    ]
    t = pd.DataFrame(rows, columns=["Dataset", "Coverage", "Years", "Resolution", "Legend", "Source"])
    t.to_csv(cfg["out"] / "tables" / "data_sources.csv", index=False)
    write_tex(
        t,
        cfg["out"] / "tables" / "data_sources.tex",
        "Reference datasets used for the Andean zone.",
        "tab:data_sources",
        index=False,
    )
    ym = [
        (k, kk, vv)
        for k, v in cfg["year_match"].items()
        for kk, vv in (v.items() if isinstance(v, dict) else [(k, v)])
    ]
    y = pd.DataFrame(ym, columns=["source", "national year", "MCD12Q1 year"])
    y.to_csv(cfg["out"] / "tables" / "year_matching.csv", index=False)
    write_tex(
        y,
        cfg["out"] / "tables" / "year_matching.tex",
        "Year matching between national maps and MCD12Q1.",
        "tab:year_matching",
        index=False,
    )
    print(t.to_string(index=False))


def step_export(cfg: dict) -> None:
    dst = Path(cfg["paper_repo"]).expanduser()
    if not dst.exists():
        print(f"paper repo not found: {dst}")
        return
    for sub, pats in (("figures", ("*.pdf", "*.png")), ("tables", ("*.tex", "*.csv"))):
        out = dst / sub / "exp008"
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for pat in pats:
            for f in (cfg["out"] / sub).glob(pat):
                shutil.copy2(f, out / f.name)
                n += 1
        print(f"{n} files → {out}")


STEPS = ["points", "density", "crosstabs", "wetlands", "exp007", "stability", "tables", "export"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    args = ap.parse_args()
    cfg = load_cfg()
    for s in STEPS:
        if args.step in (s, "all") and not (args.step == "all" and s == "export"):
            print(f"=== {s}", flush=True)
            globals()[f"step_{s}"](cfg)


if __name__ == "__main__":
    main()
