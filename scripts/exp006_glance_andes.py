"""EXP006: GLanCE training points in the Andes (Colombia, Ecuador, Peru, ≥ 1500 m) vs national maps.

Steps (each skips work already on disk):
  region     country borders (Natural Earth) + Copernicus DEM GLO-90 mosaic → Andean zone mask
  points     GLanCE points in the three countries, elevation at 90 m, zone flag → points.parquet
  extract    national land cover (every edition), ecosystems, Ramsar, soil points and Peru degraded areas at
             each point → points_national.parquet, labels found → labels_found.csv
  stability  are GLanCE "no change" points stable in the national editions within their segment years?
  compare    GLanCE classes vs national semantic groups (páramo, puna, bofedal/humedal, pasture, …)
  figures

python scripts/exp006_glance_andes.py all
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from bridge_lc.config import REPO_ROOT, load_yaml

CFG_PATH = REPO_ROOT / "experiments/exp006_glance_andes/experiment.yaml"
STAC_PC = "https://planetarycomputer.microsoft.com/api/stac/v1"
GLANCE_L1 = {1: "Water", 2: "Ice/snow", 3: "Developed", 4: "Barren", 5: "Trees", 6: "Shrub", 7: "Herbaceous"}
GLANCE_L2 = {
    1: "Water",
    2: "Ice/snow",
    3: "Developed",
    4: "Soil",
    5: "Rock",
    6: "Beach/sand",
    7: "Deciduous",
    8: "Evergreen",
    9: "Mixed",
    10: "Shrub",
    11: "Grassland",
    12: "Agriculture",
    13: "Moss/lichen",
}
GLANCE_DATASETS = {
    1: "STEP",
    2: "CLUSTERING",
    3: "LCMAP",
    4: "ABoVE",
    5: "MapBiomas",
    902: "Feedback",
    999: "Training_augment",
    700: "MODIS_algo",
    701: "GeoWiki",
    702: "RadEarth",
    703: "Collaborator_data",
    704: "BU_team_collected",
    705: "GLC30",
    706: "LUCAS",
    707: "ASB_crop",
}


def _load_exp003():
    spec = importlib.util.spec_from_file_location("exp003", REPO_ROOT / "scripts/exp003_ec_sites_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E3 = _load_exp003()  # norm() for MAATE labels (mixed encodings), land_cover_levels(), palette


def load_cfg() -> dict:
    cfg = load_yaml(CFG_PATH)
    cfg["root"] = Path(cfg["data_root"]).expanduser()
    cfg["out"] = REPO_ROOT / cfg["output_dir"]
    cfg["out"].mkdir(parents=True, exist_ok=True)
    return cfg


def out(cfg: dict, name: str) -> Path:
    return cfg["out"] / name


# --------------------------------------------------------------------------- region
def countries(cfg: dict):
    import geopandas as gpd
    import requests
    from shapely.geometry import box

    path = out(cfg, "countries.gpkg")
    if path.exists():
        return gpd.read_file(path)
    zdir = REPO_ROOT / "data/external/naturalearth"
    zdir.mkdir(parents=True, exist_ok=True)
    zpath = zdir / "ne_10m_admin_0_countries.zip"
    if not zpath.exists():
        r = requests.get(cfg["natural_earth"], timeout=120, headers={"User-Agent": "bridge-lc"})
        r.raise_for_status()
        zpath.write_bytes(r.content)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(zdir)
    g = gpd.read_file(zdir / "ne_10m_admin_0_countries.shp")
    g = g[g.ADM0_A3.isin(cfg["countries"])][["ADM0_A3", "geometry"]].rename(columns={"ADM0_A3": "country"})
    g = g.to_crs(4326).clip(box(*cfg["glance_bbox"])).reset_index(drop=True)  # drops the Galápagos
    g.to_file(path)
    return g


def dem_search(cfg: dict, bbox, signed: bool = False) -> list:
    """Copernicus DEM STAC items over ``bbox``, in 4° chunks with retries (big searches time out)."""
    from pystac_client import Client

    modifier = None
    if signed:
        import planetary_computer

        modifier = planetary_computer.sign_inplace
    client = Client.open(STAC_PC, modifier=modifier)
    x0, y0, x1, y1 = bbox
    items = {}
    for xa in np.arange(np.floor(x0), x1, 4.0):
        for ya in np.arange(np.floor(y0), y1, 4.0):
            box = [float(xa), float(ya), float(min(xa + 4, x1)), float(min(ya + 4, y1))]
            found = E3._retry(
                lambda box=box: list(
                    client.search(collections=[cfg["zone"]["dem_collection"]], bbox=box, limit=100).items()
                ),
                tries=5,
            )
            items.update({it.id: it for it in found})
    return list(items.values())


def dem_items(cfg: dict, bbox) -> list[dict]:
    """Copernicus DEM tiles (unsigned hrefs + bbox), cached as JSON."""
    path = out(cfg, "dem_items.json")
    if path.exists():
        return json.loads(path.read_text())
    rows = [{"id": it.id, "href": it.assets["data"].href, "bbox": it.bbox} for it in dem_search(cfg, bbox)]
    path.write_text(json.dumps(rows))
    return rows


def step_region(cfg: dict) -> None:
    import rasterio
    from rasterio.features import rasterize

    z = cfg["zone"]
    dem_path, zone_path = out(cfg, "dem_0p0025.tif"), out(cfg, f"zone_{z['min_elevation_m']}m.tif")
    if zone_path.exists():
        print("zone exists, skipping")
        return
    c = countries(cfg)
    bbox = [float(v) for v in c.total_bounds]
    items_meta = dem_items(cfg, bbox)
    print(f"{len(items_meta)} DEM tiles over {np.round(bbox, 2).tolist()}", flush=True)
    if not dem_path.exists():
        import rioxarray  # noqa: F401  (.rio accessor)
        from odc.stac import load

        t0 = time.time()
        items = dem_search(cfg, bbox, signed=True)
        ds = load(
            items,
            bands=["data"],
            crs="EPSG:4326",
            resolution=z["dem_resolution_deg"],
            bbox=bbox,
            resampling="average",
            chunks={"x": 2048, "y": 2048},
            nodata=-32768,
            dtype="float32",
        )
        dem = ds["data"].isel(time=0).compute()
        dem.rio.write_crs(4326).rio.write_nodata(-32768).rio.to_raster(
            dem_path, compress="deflate", tiled=True
        )
        print(f"DEM mosaic {dem.shape} in {time.time() - t0:.0f} s", flush=True)
    with rasterio.open(dem_path) as src:
        dem, prof = src.read(1), src.profile
    codes = {k: i + 1 for i, k in enumerate(cfg["countries"])}
    cmask = rasterize(
        ((g, codes[k]) for g, k in zip(c.geometry, c.country, strict=True)),
        out_shape=dem.shape,
        transform=prof["transform"],
        dtype="uint8",
    )
    zone = np.where((dem >= z["min_elevation_m"]) & (cmask > 0), cmask, 0).astype("uint8")
    p = prof | {"dtype": "uint8", "nodata": 0, "compress": "deflate"}
    with rasterio.open(zone_path, "w", **p) as dst:
        dst.write(zone, 1)
        dst.update_tags(1, legend=json.dumps({v: k for k, v in codes.items()}))
    px_km2 = (z["dem_resolution_deg"] * 111.32) ** 2
    lat = prof["transform"].f + (np.arange(dem.shape[0]) + 0.5) * prof["transform"].e
    area = {
        k: round(float(((zone == v).sum(1) * np.cos(np.deg2rad(lat))).sum() * px_km2))
        for k, v in codes.items()
    }
    print(f"zone ≥ {z['min_elevation_m']} m, km² by country: {area}")
    (out(cfg, "zone_area_km2.json")).write_text(json.dumps(area))


# --------------------------------------------------------------------------- points
def glance_subset(cfg: dict):
    import geopandas as gpd
    import pyogrio

    path = REPO_ROOT / "data/raw/glance/glance_bbox_co_ec_pe.parquet"
    if path.exists():
        return gpd.read_parquet(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = pyogrio.read_dataframe(Path(cfg["glance"]).expanduser(), bbox=tuple(cfg["glance_bbox"]))
    g.to_parquet(path)
    return g


def sample_dem_90m(cfg: dict, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Elevation at each point from the native GLO-90 tiles (signed on the fly)."""
    import planetary_computer
    import rasterio

    items = dem_items(cfg, cfg["glance_bbox"])
    elev = np.full(len(lon), np.nan, "float32")
    todo = np.ones(len(lon), bool)
    for it in items:
        x0, y0, x1, y1 = it["bbox"]
        m = todo & (lon >= x0) & (lon < x1) & (lat > y0) & (lat <= y1)
        if not m.any():
            continue
        with rasterio.open(planetary_computer.sign(it["href"])) as src:
            vals = np.array([v[0] for v in src.sample(zip(lon[m], lat[m], strict=True))], "float32")
            if src.nodata is not None:
                vals[vals == src.nodata] = np.nan
        elev[m] = vals
        todo &= ~m
    return elev


def step_points(cfg: dict) -> None:
    import geopandas as gpd
    import pandas as pd
    import rasterio

    path = out(cfg, "points.parquet")
    if path.exists():
        print("points exist, skipping")
        return
    z = cfg["zone"]
    g = glance_subset(cfg)
    c = countries(cfg)
    g = gpd.sjoin(g.to_crs(4326), c, how="inner", predicate="within").drop(columns="index_right")
    with rasterio.open(out(cfg, "dem_0p0025.tif")) as src:
        coarse = np.array([v[0] for v in src.sample(zip(g.geometry.x, g.geometry.y, strict=True))], "float32")
    g["elev_275m"] = coarse
    near = g[g.elev_275m >= z["min_elevation_m"] - 500].copy()  # 90 m sampling only near the zone
    t0 = time.time()
    near["elev_m"] = sample_dem_90m(cfg, near.geometry.x.to_numpy(), near.geometry.y.to_numpy())
    print(f"sampled {len(near)} points at 90 m in {time.time() - t0:.0f} s", flush=True)
    g = g.join(near["elev_m"])
    g["in_zone"] = g.elev_m >= z["min_elevation_m"]
    g["elev_band"] = pd.cut(g.elev_m, z["bands_m"], right=False).astype(str)
    g["l1"] = g.Glance_Class_ID_level1.map(GLANCE_L1)
    g["l2"] = g.Glance_Class_ID_level2.map(GLANCE_L2).fillna("(none)")
    g["source"] = g.Dataset_Code.map(GLANCE_DATASETS).fillna(g.Dataset_Code.astype(str))
    g.to_parquet(path)
    zg = g[g.in_zone]
    print(f"{len(g)} GLanCE points in CO/EC/PE, {len(zg)} at ≥ {z['min_elevation_m']} m")
    print(pd.crosstab(zg.country, zg.source, margins=True).to_string())
    print(pd.crosstab(zg.l2, zg.country, margins=True).to_string())
    print(pd.crosstab(zg.Change, zg.country, margins=True).to_string())


# --------------------------------------------------------------------------- extract
def polygon_layer(path: Path) -> str | None:
    """Largest polygon layer of a multi-layer source (file geodatabases); None for single-layer files."""
    import pyogrio

    layers = pyogrio.list_layers(path)
    if len(layers) <= 1:
        return None
    best = max(
        (lyr for lyr, gt in layers if gt and "Polygon" in gt),
        key=lambda lyr: pyogrio.read_info(path, layer=lyr)["features"],
    )
    return best


def join_layer(path: Path, pts, columns: list[str]):
    """Attributes of the polygon containing each point (first match), indexed like ``pts``."""
    import geopandas as gpd
    import pyogrio

    layer = polygon_layer(path)
    info = pyogrio.read_info(path, layer=layer)
    p = pts[["geometry"]].to_crs(info["crs"])
    x0, y0, x1, y1 = p.total_bounds
    pad = max(x1 - x0, y1 - y0) * 0.001 + 1e-6
    poly = pyogrio.read_dataframe(
        path, layer=layer, columns=columns, bbox=(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    )
    poly = poly[poly.geometry.notna()]
    j = gpd.sjoin(p, poly, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    return j[columns].reindex(pts.index)


def clc_levels(code) -> tuple[str, str, str]:
    """CORINE code (e.g. '3.2.1.1', '32111', 3211) → level-1, level-2, level-3 code strings."""
    import re

    d = re.sub(r"\D", "", str(code)) if code is not None else ""
    return d[:1], d[:2], d[:3]


def step_extract(cfg: dict) -> None:
    import geopandas as gpd
    import pandas as pd
    import pyogrio
    import rasterio

    path = out(cfg, "points_national.parquet")
    if path.exists():
        print("national attributes exist, skipping")
        return
    root = cfg["root"]
    g = gpd.read_parquet(out(cfg, "points.parquet"))
    g = g[g.in_zone].copy()
    found = []  # (layer, field, label, n points)

    def note(layer, field, series):
        for v, n in series.value_counts().items():
            found.append({"layer": layer, "field": field, "label": v, "n_points": int(n)})

    for country in cfg["countries"]:
        pts = g[g.country == country]
        if not len(pts):
            continue
        t0 = time.time()
        # land cover, every edition
        for ed in cfg["land_cover"].get(country) or []:
            src = root / ed["path"]
            y = ed["year"]
            if "label" in ed and "code" not in ed:  # one label field, no hierarchy (Peru 2015)
                a = join_layer(src, pts, [ed["label"]])
                g.loc[pts.index, f"lc{y}_label"] = a[ed["label"]].map(lambda v: E3.norm(v) or None)
                note(f"{country}_lc{y}", "label", g.loc[pts.index, f"lc{y}_label"].dropna())
            elif country == "ECU":
                cols = [
                    f for f in pyogrio.read_info(src)["fields"] if f not in ("area_super", "are", "objectid")
                ]
                a = join_layer(src, pts, cols)
                l1f, l2f = E3.land_cover_levels(a.dropna(how="all").assign(geometry=None))
                g.loc[pts.index, f"lc{y}_l1"] = a[l1f].map(E3.norm) if l1f else None
                g.loc[pts.index, f"lc{y}_l2"] = a[l2f].map(E3.norm) if l2f else None
                note(f"ECU_lc{y}", "level2", g.loc[pts.index, f"lc{y}_l2"].dropna())
            else:
                a = join_layer(src, pts, [ed["code"], ed["label"]])
                lv = a[ed["code"]].map(lambda c: clc_levels(c) if pd.notna(c) else ("", "", ""))
                for i, name in enumerate(("l1", "l2", "l3")):
                    g.loc[pts.index, f"lc{y}_{name}"] = lv.map(lambda t, i=i: t[i] or None)
                g.loc[pts.index, f"lc{y}_label"] = a[ed["label"]].map(E3.norm)
                note(f"COL_lc{y}", "label", g.loc[pts.index, f"lc{y}_label"].dropna())
            print(
                f"  [{country}] land cover {y}: {a.notna().any(axis=1).sum()}/{len(pts)} points", flush=True
            )
        # ecosystems
        for eco in cfg["ecosystems"].get(country) or []:
            cols = [eco["label"], *eco.get("extra", [])]
            a = join_layer(root / eco["path"], pts, cols)
            regional = eco["name"].startswith("per_")
            col = "eco_per" if regional else f"eco_{eco['name']}"
            vals = a[eco["label"]].map(lambda v: E3.norm(v) or None)
            if regional:  # one column for all Peruvian regional maps (they do not overlap)
                hit = vals.notna()
                g.loc[vals[hit].index, "eco_per"] = vals[hit]
                g.loc[vals[hit].index, "eco_per_region"] = eco["name"]
            else:
                g.loc[pts.index, col] = vals
                for x in eco.get("extra", []):
                    g.loc[pts.index, f"{col}_{x.lower()}"] = a[x].map(lambda v: E3.norm(v) or None)
            note(eco["name"], eco["label"], vals.dropna())
            print(f"  [{country}] {eco['name']}: {vals.notna().sum()}/{len(pts)} points", flush=True)
        # Peru degraded areas (annual rasters)
        da = cfg["degraded_areas"].get(country)
        if da:
            xy = list(zip(pts.geometry.x, pts.geometry.y, strict=True))
            for y in da["years"]:
                with rasterio.open(root / da["glob"].format(year=y)) as src:
                    v = np.array([s[0] for s in src.sample(xy)], "float32")
                    if src.nodata is not None:
                        v[v == src.nodata] = np.nan
                g.loc[pts.index, f"ad{y}"] = v
            print(f"  [{country}] degraded areas {da['years'][0]}–{da['years'][-1]} sampled", flush=True)
        # wetlands and soil points (Ecuador)
        wet = cfg["wetlands"].get(country) or {}
        if "bofedal_inventory" in wet:  # Peru: inside an inventoried bofedal, and distance to the nearest one
            src = root / wet["bofedal_inventory"]
            a = join_layer(src, pts, ["desc_cober"])
            g.loc[pts.index, "bofedal_inv"] = a["desc_cober"].notna()
            x0, y0, x1, y1 = pts.total_bounds
            bof = pyogrio.read_dataframe(src, columns=[], bbox=(x0 - 0.02, y0 - 0.02, x1 + 0.02, y1 + 0.02))
            near = gpd.sjoin_nearest(
                pts[["geometry"]].to_crs(32718),
                bof[["geometry"]].to_crs(32718),
                how="left",
                max_distance=cfg["wetlands"]["bofedal_max_distance_m"],
                distance_col="bofedal_dist_m",
            )
            near = near[~near.index.duplicated(keep="first")]
            g.loc[pts.index, "bofedal_dist_m"] = near["bofedal_dist_m"]
            print(
                f"  [{country}] bofedal inventory: {int(a['desc_cober'].notna().sum())} points inside, "
                f"{int(near['bofedal_dist_m'].notna().sum())} within "
                f"{cfg['wetlands']['bofedal_max_distance_m']} m",
                flush=True,
            )
        if "ramsar" in wet:
            a = join_layer(root / wet["ramsar"], pts, ["nombre"])
            g.loc[pts.index, "ramsar"] = a["nombre"].map(lambda v: E3.norm(v) or None)
            soil = pd.read_csv(root / wet["soil_points"])
            sp = gpd.GeoDataFrame(
                {"soil_cover": soil["Cobertura"].map(E3.norm)},
                geometry=gpd.points_from_xy(soil.lon_wgs84, soil.lat_wgs84),
                crs=4326,
            ).to_crs(32717)
            near = gpd.sjoin_nearest(
                pts[["geometry"]].to_crs(32717),
                sp,
                how="left",
                max_distance=cfg["wetlands"]["soil_point_radius_m"],
                distance_col="soil_dist_m",
            )
            near = near[~near.index.duplicated(keep="first")]
            g.loc[pts.index, "soil_cover"] = near["soil_cover"]
            g.loc[pts.index, "soil_dist_m"] = near["soil_dist_m"]
            print(
                f"  [{country}] Ramsar {a['nombre'].notna().sum()}, soil points ≤ "
                f"{cfg['wetlands']['soil_point_radius_m']} m: {near['soil_cover'].notna().sum()}",
                flush=True,
            )
        print(f"[{country}] {len(pts)} points done in {time.time() - t0:.0f} s", flush=True)
    g.to_parquet(path)
    pd.DataFrame(found).groupby(["layer", "field", "label"], as_index=False).n_points.sum().sort_values(
        ["layer", "n_points"], ascending=[True, False]
    ).to_csv(out(cfg, "labels_found.csv"), index=False)
    print(f"→ {path.name}, labels_found.csv")


# --------------------------------------------------------------------------- groups
def load_groups(cfg: dict) -> dict:
    return load_yaml(REPO_ROOT / cfg["groups_file"])


def clc_group(code, rules: dict):
    if not isinstance(code, str) or not code:
        return None
    for n in range(len(code), 0, -1):
        if code[:n] in rules:
            return rules[code[:n]]
    return None


def _kw(label: str, words: list[str]) -> bool:
    """True if a keyword starts a word in ``label`` (RIO matches RIOS, not TERRITORIO or SUPERIOR)."""
    import re

    return any(re.search(r"\b" + re.escape(w), label) for w in words)


def eco_group(label, rules: list):
    if not isinstance(label, str) or not label:
        return None
    for r in rules:
        if label in r.get("names", []) or _kw(label, r.get("contains", [])):
            return r["group"]
    return "UNMATCHED"


def national_columns(g, cfg: dict, G: dict):
    """Per point: harmonised class per land-cover edition (stab_<year>), land-cover and ecosystem groups."""
    import pandas as pd

    out_cols = {}
    for country, eds in cfg["land_cover"].items():
        sel = g.country == country
        for ed in eds or []:
            y = ed["year"]
            if "code" not in ed and country != "ECU":  # label-only edition (Peru 2015): no stability class
                rules = G.get(f"{country.lower()}_land_cover", []) + G["ecosystems"]  # e.g. per_land_cover
                out_cols.setdefault(f"grp_lc{y}", pd.Series(index=g.index, dtype=object))
                out_cols[f"grp_lc{y}"][sel] = (
                    g.loc[sel, f"lc{y}_label"]
                    .map(lambda v, r=rules: eco_group(v, r))
                    .replace("UNMATCHED", None)
                )
            elif country == "ECU":
                l2 = g.loc[sel, f"lc{y}_l2"]
                out_cols.setdefault(f"stab_{y}", pd.Series(index=g.index, dtype=object))
                out_cols[f"stab_{y}"][sel] = l2.map(lambda v: (G["ecu_land_cover"].get(v) or {}).get("stab"))
                out_cols.setdefault(f"grp_lc{y}", pd.Series(index=g.index, dtype=object))
                out_cols[f"grp_lc{y}"][sel] = l2.map(
                    lambda v: (G["ecu_land_cover"].get(v) or {}).get("group")
                )
            else:
                code = (
                    g.loc[sel, f"lc{y}_l1"].fillna("")
                    + g.loc[sel, f"lc{y}_l2"].fillna("").str[1:]
                    + g.loc[sel, f"lc{y}_l3"].fillna("").str[2:]
                )
                code = code.where(~code.str.startswith("9"), None)  # clouds
                out_cols.setdefault(f"stab_{y}", pd.Series(index=g.index, dtype=object))
                out_cols[f"stab_{y}"][sel] = code.where(code.str.len() >= 3).str[:3]
                out_cols.setdefault(f"grp_lc{y}", pd.Series(index=g.index, dtype=object))
                out_cols[f"grp_lc{y}"][sel] = code.map(lambda c: clc_group(c, G["col_clc"]))
    # Peru: national MINAM map first (one legend nationwide), regional maps only where it has no label
    eco_cols = [
        c for c in ("eco_maate_ecosistemas", "eco_ideam_eco_2024", "eco_minam_eco_2018", "eco_per") if c in g
    ]
    eco = pd.Series(index=g.index, dtype=object)
    eco_label = pd.Series(index=g.index, dtype=object)
    for c in eco_cols:
        eco_label = eco_label.fillna(g[c])
    eco = eco_label.map(lambda v: eco_group(v, G["ecosystems"]))
    out_cols["grp_eco"] = eco
    out_cols["wet_flag"] = eco_label.map(lambda v: isinstance(v, str) and _kw(v, G["wet_keywords"]))
    lc_cmp = pd.Series(index=g.index, dtype=object)
    for country, y in G["compare_edition"].items():
        sel = g.country == country
        lc_cmp[sel] = out_cols[f"grp_lc{y}"][sel]
    out_cols["grp_lc"] = lc_cmp
    # Combined national description. The ecosystem map replaces land cover only for páramo / puna / wetland /
    # snow / water AND only where land cover is natural or missing; otherwise it is kept as context.
    natural = set(G["lc_natural_groups"]) - {None}
    lc_natural = lc_cmp.isna() | lc_cmp.isin(natural)
    # precedence table (ecohydrology review 2026-11-20): which ecosystem groups may replace each land-cover
    # group, so a coarse ecosystem polygon never overwrites a more specific land-cover class
    allowed = {("null" if k in (None, "null") else k): set(v) for k, v in G["eco_override"].items()}
    lc_key = lc_cmp.fillna("null")
    override = (
        pd.Series([e in allowed.get(k, set()) for k, e in zip(lc_key, eco, strict=True)], index=g.index)
        & eco.notna()
    )
    comb = lc_cmp.copy()
    comb[override] = eco[override]
    comb[lc_cmp.isna() & ~override] = eco[lc_cmp.isna() & ~override]  # Peru: ecosystems only
    out_cols["eco_context"] = eco.where(~override & lc_cmp.notna() & eco.notna())
    # Colombia páramo land cover 1:25k: peat / swamp → wetland; herbazal / arbustal inside a complex → páramo
    p25 = G.get("col_paramo_25k")
    if p25 and "eco_ideam_paramo_cover_25k_codigo" in g:
        code = g["eco_ideam_paramo_cover_25k_codigo"].astype(str).str.replace(r"\D", "", regex=True)
        wet = (
            code.str.startswith(tuple(p25["wetland_codes"])) & g["eco_ideam_paramo_cover_25k_codigo"].notna()
        )
        par = code.str.startswith(tuple(p25["paramo_codes"])) & lc_natural
        comb[par] = "paramo"
        comb[wet] = "wetland"
    # Peru bofedal inventory 2023: inside a polygon → wetland where land cover is natural or missing
    if G.get("per_bofedal_overlay") and "bofedal_inv" in g:
        comb[(g["bofedal_inv"] == True) & lc_natural] = "wetland"  # noqa: E712 (object column with NaN)
    out_cols["grp_nat"] = comb.replace("UNMATCHED", None)
    # structure kept separately: matorral stays shrub even where an ecosystem map calls the unit páramo / puna
    out_cols["grp_struct"] = lc_cmp.where(lc_cmp.notna(), eco).replace("UNMATCHED", None)
    # Polylepis / quenoal / high-Andean relict woodland: low-stature woodland in a páramo or puna matrix
    hi = G.get("high_andean_forest_keywords", [])
    out_cols["high_andean_forest"] = eco_label.map(lambda v: isinstance(v, str) and _kw(v, hi))
    return pd.DataFrame(out_cols)


# --------------------------------------------------------------------------- stability
def step_stability(cfg: dict) -> None:
    """GLanCE 'no change' points (and 'change' points as control) vs national editions in their span."""
    import geopandas as gpd
    import pandas as pd

    G = load_groups(cfg)
    g = gpd.read_parquet(out(cfg, "points_national.parquet"))
    nat = national_columns(g, cfg, G)
    g = g.join(nat)
    g.drop(columns="geometry").assign(lon=g.geometry.x, lat=g.geometry.y).to_parquet(
        out(cfg, "points_groups.parquet")
    )
    rows, noise = [], []
    for country in ("ECU", "COL"):
        years = [e["year"] for e in cfg["land_cover"][country]]
        d = g[g.country == country]
        stab = d[[f"stab_{y}" for y in years]].copy()
        l1 = d[[f"lc{y}_l1" for y in years]].replace("", None).copy()
        inside = np.column_stack([(d.Start_Year <= y) & (d.End_Year >= y) for y in years])
        stab = stab.where(inside)
        l1 = l1.where(inside)
        res = pd.DataFrame(index=d.index)
        res["n_editions"] = stab.notna().sum(1)
        res["stable_harmonised"] = stab.nunique(axis=1, dropna=True).eq(1).where(res.n_editions >= 2)
        res["stable_l1"] = l1.nunique(axis=1, dropna=True).eq(1).where(l1.notna().sum(1) >= 2)
        res["sequence"] = stab.apply(
            lambda r: " → ".join(dict.fromkeys(v for v in r if isinstance(v, str))), axis=1
        )
        rows.append(res)
        for a, b in zip(years[:-1], years[1:], strict=True):
            va, vb = d[f"stab_{a}"], d[f"stab_{b}"]
            ok = va.notna() & vb.notna()
            noise.append(
                {
                    "country": country,
                    "from": a,
                    "to": b,
                    "n": int(ok.sum()),
                    "disagree_share": float((va[ok] != vb[ok]).mean()),
                }
            )
    st = g.drop(columns="geometry").join(pd.concat(rows), how="inner")
    # Peru: MINAM degraded-area codes within the segment years (legend of codes 1 / 2 not documented locally)
    pe = g[g.country == "PER"].drop(columns="geometry")
    ad_years = cfg["degraded_areas"]["PER"]["years"]
    ad = pe[[f"ad{y}" for y in ad_years]].where(
        np.column_stack([(pe.Start_Year <= y) & (pe.End_Year >= y) for y in ad_years])
    )
    pe = pe.assign(
        ad_any=ad.notna().any(axis=1),
        ad_code1=(ad == 1).any(axis=1),
        ad_code2=(ad == 2).any(axis=1),
    )
    st.to_parquet(out(cfg, "stability_points.parquet"))
    pe.to_parquet(out(cfg, "stability_points_peru.parquet"))
    noise = pd.DataFrame(noise)
    noise.to_csv(out(cfg, "map_noise_consecutive_editions.csv"), index=False)
    tested = st[st.n_editions >= 2]
    summ = (
        tested.groupby(["country", "Change"])
        .agg(
            n=("n_editions", "size"),
            editions_median=("n_editions", "median"),
            stable_harmonised=("stable_harmonised", "mean"),
            stable_l1=("stable_l1", "mean"),
        )
        .round(3)
    )
    by_class = (
        tested[~tested.Change]
        .groupby(["country", "l1"])
        .agg(
            n=("n_editions", "size"),
            stable_harmonised=("stable_harmonised", "mean"),
            stable_l1=("stable_l1", "mean"),
        )
        .round(3)
    )
    by_grp = (
        tested[~tested.Change]
        .groupby(["country", "grp_lc"])
        .agg(n=("n_editions", "size"), stable_harmonised=("stable_harmonised", "mean"))
        .round(3)
    )
    summ.to_csv(out(cfg, "stability_summary.csv"))
    by_class.to_csv(out(cfg, "stability_by_glance_class.csv"))
    by_grp.to_csv(out(cfg, "stability_by_national_group.csv"))
    pe_summ = pe.groupby("Change")[["ad_any", "ad_code1", "ad_code2"]].mean().round(3)
    pe_summ.to_csv(out(cfg, "stability_peru_degraded.csv"))
    with pd.option_context("display.width", 200):
        print(
            "Share of points with the same national class in every edition inside the GLanCE segment\n", summ
        )
        print("\n'No change' points by GLanCE level-1 class\n", by_class)
        print("\n'No change' points by national group (comparison edition)\n", by_grp)
        print(
            "\nMap noise: consecutive editions disagreeing (harmonised classes, all zone points)\n",
            noise.round(3).to_string(index=False),
        )
        print("\nPeru: share of points with a MINAM degraded-area code in the segment years\n", pe_summ)


# --------------------------------------------------------------------------- compare
def step_compare(cfg: dict) -> None:
    import pandas as pd

    G = load_groups(cfg)
    g = pd.read_parquet(out(cfg, "points_groups.parquet"))
    g = g[~g.Change]

    def agreement(l1, l2, nat):
        if not isinstance(nat, str):
            return None
        key = l2 if l2 in G["compatible_l2"] else l1
        full = G["compatible_l2"].get(key) or G["compatible"].get(key, [])
        if nat in full:
            return "consistent"
        return "partial" if nat in G["partial"].get(key, []) else "inconsistent"

    g["agreement"] = [agreement(a, b, n) for a, b, n in zip(g.l1, g.l2, g.grp_nat, strict=True)]
    g["consistent"] = g.agreement.map({"consistent": True, "partial": True, "inconsistent": False})
    g.to_parquet(out(cfg, "points_compare.parquet"))
    tabs = {}
    for country, d in g.groupby("country"):
        tabs[f"{country}_l1_x_nat"] = pd.crosstab(d.l1, d.grp_nat.fillna("(no map)"))
        tabs[f"{country}_l2_x_nat"] = pd.crosstab(d.l2, d.grp_nat.fillna("(no map)"))
        tabs[f"{country}_l2_x_eco"] = pd.crosstab(d.l2, d.grp_eco.fillna("(no map)"))
        tabs[f"{country}_l2_x_lc"] = pd.crosstab(d.l2, d.grp_lc.fillna("(no map)"))
    xdir = cfg["out"] / "crosstabs"
    xdir.mkdir(exist_ok=True)
    for k, t in tabs.items():
        t.to_csv(xdir / f"{k}.csv")
    herb = g[(g.l1 == "Herbaceous")]
    share = pd.crosstab([herb.country, herb.l2], herb.grp_nat.fillna("(no map)"), normalize="index").round(3)
    share.to_csv(out(cfg, "herbaceous_national_share.csv"))
    band = pd.crosstab(
        [herb.country, herb.elev_band], herb.grp_nat.fillna("(no map)"), normalize="index"
    ).round(3)
    band.to_csv(out(cfg, "herbaceous_national_share_by_elevation.csv"))
    # GLanCE level-2 Grassland only (review 2026-11-20: the table above mixes in Herbaceous without level 2)
    gr = g[g.l2 == "Grassland"]
    gband = (
        pd.crosstab([gr.country, gr.elev_band], gr.grp_nat.fillna("(no map)"), normalize="index")
        .mul(100)
        .round(1)
    )
    gband["n"] = gr.groupby(["country", "elev_band"]).size()
    gband.to_csv(out(cfg, "grassland_national_share_by_elevation.csv"))
    gstruct = pd.crosstab(
        [gr.country, gr.elev_band], gr.grp_struct.fillna("(no map)"), normalize="index"
    ).mul(100)
    gstruct.round(1).to_csv(out(cfg, "grassland_structure_share_by_elevation.csv"))
    print("\nGLanCE Grassland only: national group by elevation band (row %, n = points)\n", gband)
    cons = pd.crosstab([g.country, g.l1, g.l2], g.agreement.fillna("no map"), normalize="index").round(3)
    cons["n"] = g.groupby(["country", "l1", "l2"]).size()
    if "eco_per_region" in g:
        pe = g[(g.country == "PER") & (g.l1 == "Herbaceous")]
        reg = pd.crosstab(pe.eco_per_region.fillna("(no regional map)"), pe.grp_nat.fillna("(no map)"))
        reg.to_csv(out(cfg, "peru_herbaceous_by_region.csv"))
    pe = g[g.country == "PER"]
    if "eco_minam_eco_2018" in pe and "eco_per" in pe:  # national vs regional ecosystem maps (same legend)
        both = pe[pe.eco_minam_eco_2018.notna() & pe.eco_per.notna()]
        nat = both.eco_minam_eco_2018.map(lambda v: eco_group(v, G["ecosystems"]))
        regl = both.eco_per.map(lambda v: eco_group(v, G["ecosystems"]))
        pd.crosstab(nat.rename("national_2018"), regl.rename("regional")).to_csv(
            out(cfg, "peru_national_vs_regional_ecosystems.csv")
        )
        print(
            f"\nPeru: national vs regional ecosystem group agree at {(nat == regl).mean():.1%} "
            f"of {len(both)} points"
        )
    if "bofedal_dist_m" in pe:  # GLanCE class vs distance to the nearest inventoried bofedal
        dist = pe.bofedal_dist_m.where(pe.bofedal_inv != True, 0.0)  # noqa: E712
        ring = pd.cut(dist, [-1, 0, 100, 500, 1000], labels=["inside", "≤100 m", "100–500 m", "500–1000 m"])
        ring = ring.astype(object).fillna("> 1000 m")
        bt = pd.crosstab(pe.l1 + " / " + pe.l2, ring)[
            ["inside", "≤100 m", "100–500 m", "500–1000 m", "> 1000 m"]
        ]
        bt.to_csv(out(cfg, "peru_bofedal_distance_by_glance_class.csv"))
        print("\nPeru: GLanCE class vs distance to the nearest inventoried bofedal (2023)\n", bt)
    cons.to_csv(out(cfg, "consistency_by_class.csv"))
    unmatched = pd.concat([g.loc[g.grp_eco == "UNMATCHED", c] for c in g if c.startswith("eco_") and c in g])
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("GLanCE Herbaceous points: share per national group (rows = country, GLanCE level 2)\n", share)
        print("\nby elevation band\n", band)
        print("\nAgreement of GLanCE classes with the national group\n", cons)
        print("\nUnmatched ecosystem labels:", sorted(set(unmatched.dropna()))[:30])


# --------------------------------------------------------------------------- figures
DISPLAY = [  # national groups folded to ≤ 8 hues + neutral (dataviz: no 9th generated hue)
    ("Páramo / jalca", ["paramo"]),
    ("Puna", ["puna"]),
    ("Wetland / bofedal", ["wetland"]),
    ("Pasture / deforested Amazon", ["pasture", "deforested_amazon"]),
    ("Agriculture / mosaics", ["agriculture"]),
    ("Shrub / secondary", ["shrubland", "secondary", "herbaceous_other"]),
    ("Forest / plantation", ["forest", "dry_forest", "plantation"]),
    ("Other (bare, snow, water, urban)", ["bare", "snow_ice", "water", "urban"]),
]
COUNTRY_NAME = {"COL": "Colombia", "ECU": "Ecuador", "PER": "Peru"}


def display_group(series):
    lut = {g: name for name, gs in DISPLAY for g in gs}
    return series.map(lambda v: lut.get(v, "No national map"))


def step_figures(cfg: dict) -> None:
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import pandas as pd
    import rasterio
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    PAL, NEUTRAL, INK, MUTED = E3.PALETTE, E3.NEUTRAL, E3.INK, E3.MUTED
    colors = dict(
        zip(
            [n for n, _ in DISPLAY],
            [PAL[2], PAL[3], PAL[0], PAL[1], PAL[4], PAL[6], PAL[5], "#8a8984"],
            strict=True,
        )
    )
    colors["No national map"] = NEUTRAL
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fdir = cfg["out"] / "figures"
    fdir.mkdir(exist_ok=True)
    g = pd.read_parquet(out(cfg, "points_compare.parquet"))
    g["nat_display"] = display_group(g.grp_nat)
    order = [n for n, _ in DISPLAY] + ["No national map"]
    zmin = cfg["zone"]["min_elevation_m"]

    # 1. zone and points
    c = gpd.read_file(out(cfg, "countries.gpkg"))
    with rasterio.open(out(cfg, f"zone_{zmin}m.tif")) as src:
        zone, b = src.read(1), src.bounds
    l1_order = ["Herbaceous", "Trees", "Shrub", "Water", "Barren", "Developed", "Ice/snow"]
    l1_col = dict(zip(l1_order, [PAL[3], PAL[5], PAL[6], PAL[0], "#8a8984", PAL[7], PAL[2]], strict=True))
    fig, ax = plt.subplots(figsize=(8.5, 13))
    ax.imshow(
        np.where(zone > 0, 1, np.nan),
        extent=(b.left, b.right, b.bottom, b.top),
        cmap=ListedColormap([NEUTRAL]),
        interpolation="nearest",
    )
    c.boundary.plot(ax=ax, color=MUTED, lw=0.6)
    for k in l1_order:
        d = g[g.l1 == k]
        ax.scatter(
            d.lon,
            d.lat,
            s=1.5 if k in ("Herbaceous", "Trees") else 5,
            color=l1_col[k],
            lw=0,
            label=f"{k} ({len(d):,})",
        )
    ax.set_xlim(b.left, b.right), ax.set_ylim(b.bottom, b.top)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", frameon=False, markerscale=5, title="GLanCE level 1 (no-change points)")
    ax.set_title(
        f"Andean zone ≥ {zmin} m (grey) and GLanCE points, Colombia · Ecuador · Peru", loc="left", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(fdir / "zone_points_map.png", dpi=130)
    plt.close(fig)

    # 2. stability of 'no change' points
    st = pd.read_parquet(out(cfg, "stability_points.parquet"))
    st = st[(st.n_editions >= 2) & ~st.Change]
    noise = pd.read_csv(out(cfg, "map_noise_consecutive_editions.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, country in zip(axes[:2], ("ECU", "COL"), strict=True):
        d = st[st.country == country]
        cls = [k for k in l1_order if (d.l1 == k).sum() >= 20]
        y = np.arange(len(cls))
        for j, (col, lab, colr) in enumerate(
            [
                ("stable_l1", "Level 1", PAL[0]),
                ("stable_harmonised", "Harmonised level 2" if country == "ECU" else "CLC level 3", PAL[1]),
            ]
        ):
            v = [d[d.l1 == k][col].mean() for k in cls]
            ax.barh(y + (j - 0.5) * 0.38, v, height=0.36, color=colr, label=lab)
            for yi, vi in zip(y, v, strict=True):
                ax.text(vi + 0.01, yi + (j - 0.5) * 0.38, f"{vi:.0%}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [f"{k} (n={int((d.l1 == k).sum()):,})" for k in cls])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.1)
        ax.set_xlabel("share with the same national class in every edition of the segment")
        eds = int(d.n_editions.median())
        ax.set_title(
            f"{COUNTRY_NAME[country]}: GLanCE 'no change' points ({eds} editions, median)",
            loc="left",
            fontsize=10.5,
        )
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax = axes[2]
    for country, colr in (("ECU", PAL[2]), ("COL", PAL[6])):
        d = noise[noise.country == country]
        ax.plot(
            [f"{a}–{str(b)[2:]}" for a, b in zip(d["from"], d["to"], strict=True)],
            d.disagree_share,
            marker="o",
            color=colr,
            lw=2,
            label=COUNTRY_NAME[country],
        )
    ax.set_ylabel("share of points whose class differs")
    ax.set_title("Map noise: consecutive national editions", loc="left", fontsize=10.5)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#ecebe8")
    fig.tight_layout()
    fig.savefig(fdir / "stability_no_change_points.png", dpi=130)
    plt.close(fig)

    # 3. what GLanCE herbaceous points are in the national maps
    herb = g[g.l1 == "Herbaceous"].copy()
    herb["glance"] = herb.l2.replace(
        {
            "(none)": "Herbaceous, no level 2",
            "Grassland": "Grassland (level 2)",
            "Agriculture": "Agriculture (level 2)",
        }
    )
    rows = [
        (cn, gl) for cn in ("COL", "ECU", "PER") for gl in ("Grassland (level 2)", "Herbaceous, no level 2")
    ]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    left = np.zeros(len(rows))
    shares = {k: [] for k in order}
    ns = []
    for cn, gl in rows:
        d = herb[(herb.country == cn) & (herb.glance == gl)]
        ns.append(len(d))
        vc = d.nat_display.value_counts(normalize=True)
        for k in order:
            shares[k].append(vc.get(k, 0.0))
    y = np.arange(len(rows))
    for k in order:
        v = np.array(shares[k])
        ax.barh(y, v, left=left, color=colors[k], label=k, height=0.7, edgecolor="white", lw=1)
        for yi, (vi, li) in enumerate(zip(v, left, strict=True)):
            if vi >= 0.06:
                ax.text(
                    li + vi / 2,
                    yi,
                    f"{vi:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if k not in ("Puna", "No national map") else INK,
                )
        left += v
    ax.set_yticks(y, [f"{COUNTRY_NAME[cn]} · {gl}  (n={n:,})" for (cn, gl), n in zip(rows, ns, strict=True)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of points (national ecosystem map where specific, otherwise national land cover)")
    ax.set_title(
        "What GLanCE herbaceous points are in the national maps (Andes ≥ 1500 m, no-change points)",
        loc="left",
        fontsize=11,
    )
    ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.16), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fdir / "glance_herbaceous_vs_national.png", dpi=130)
    plt.close(fig)

    # 4. by elevation band
    bands = cfg["zone"]["bands_m"]
    labels = [f"{a}–{b}" if b < 7000 else f"≥ {a}" for a, b in zip(bands[:-1], bands[1:], strict=True)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
    for ax, cn in zip(axes, ("COL", "ECU", "PER"), strict=True):
        d = herb[herb.country == cn]
        cut = pd.cut(d.elev_m, bands, right=False, labels=labels)
        tab = pd.crosstab(cut, d.nat_display, normalize="index").reindex(columns=order, fill_value=0)
        n = cut.value_counts().reindex(labels).fillna(0)
        x = np.arange(len(labels))
        bottom = np.zeros(len(labels))
        for k in order:
            v = tab.reindex(labels)[k].fillna(0).to_numpy()
            ax.bar(x, v, bottom=bottom, color=colors[k], width=0.8, edgecolor="white", lw=1)
            bottom += v
        ax.set_xticks(x, [f"{lab}\n(n={int(m):,})" for lab, m in zip(labels, n, strict=True)], fontsize=7.5)
        ax.set_title(f"{COUNTRY_NAME[cn]}: all GLanCE herbaceous points", loc="left", fontsize=10.5)
        ax.set_xlabel("elevation (m)")
    axes[0].set_ylabel("share of points")
    fig.legend(
        handles=[Patch(color=colors[k], label=k) for k in order],
        ncol=5,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.0),
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(fdir / "herbaceous_by_elevation.png", dpi=130)
    plt.close(fig)

    # 5. GLanCE level 1 × national group (row shares) per country
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.8))
    for ax, cn in zip(axes, ("COL", "ECU", "PER"), strict=True):
        d = g[g.country == cn]
        cls = [k for k in l1_order if (d.l1 == k).sum() >= 10]
        tab = pd.crosstab(d.l1, d.nat_display, normalize="index").reindex(
            index=cls, columns=order, fill_value=0
        )
        ax.imshow(tab.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(tab.to_numpy()):
            if v >= 0.005:
                ax.text(
                    j,
                    i,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if v > 0.6 else INK,
                )
        ax.set_xticks(
            range(len(order)),
            [o.replace(" (", "\n(").replace(" / ", " /\n") for o in order],
            fontsize=7,
            rotation=0,
        )
        ax.set_yticks(range(len(cls)), [f"{k} ({int((d.l1 == k).sum()):,})" for k in cls], fontsize=8.5)
        ax.set_title(
            f"{COUNTRY_NAME[cn]}: GLanCE level 1 (rows) vs national group", loc="left", fontsize=10.5
        )
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(fdir / "glance_l1_vs_national_heatmap.png", dpi=130)
    plt.close(fig)

    # 6. where GLanCE level 1 is inconsistent with the national group
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.5))
    for ax, cn in zip(axes, ("COL", "ECU", "PER"), strict=True):
        d = g[g.country == cn]
        c[c.country == cn].boundary.plot(ax=ax, color=MUTED, lw=0.6)
        for lab, key, colr, sz in (
            ("No national map", None, NEUTRAL, 1.5),
            ("Consistent", "consistent", PAL[0], 1.5),
            ("Partial", "partial", PAL[3], 2),
            ("Inconsistent", "inconsistent", PAL[1], 3),
        ):
            m = d.agreement.isna() if key is None else d.agreement.eq(key)
            ax.scatter(d.lon[m], d.lat[m], s=sz, color=colr, lw=0, label=f"{lab} ({int(m.sum()):,})")
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.legend(loc="lower left", frameon=False, markerscale=5, fontsize=8.5)
        ax.set_title(f"{COUNTRY_NAME[cn]}: GLanCE level 1 vs national group", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(fdir / "consistency_map.png", dpi=110)
    plt.close(fig)
    print(f"Figures in {fdir}")


STEPS = ["region", "points", "extract", "stability", "compare", "figures"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    args = ap.parse_args()
    cfg = load_cfg()
    for s in STEPS:
        if args.step in (s, "all"):
            print(f"=== {s}", flush=True)
            globals()[f"step_{s}"](cfg)


if __name__ == "__main__":
    main()
