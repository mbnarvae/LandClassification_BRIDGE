"""EXP009 — frozen foundation models vs national maps and vs MODIS IGBP (official, rebuilt), Andes 2020.

480 m stage (one feature per 16-px patch, EXP004 protocol):
    python scripts/exp009_fm_patterns.py sites      # grids (UTM, 480 m aligned), high-Andes segments, sizes
    python scripts/exp009_fm_patterns.py hls        # HLS 2020 dry + wet medians (Earth Engine)
    python scripts/exp009_fm_patterns.py s2         # Sentinel-2 L2A 2020 medians, high Andes (OlmoEarth)
    python scripts/exp009_fm_patterns.py refs       # references at every 480 m patch centre
    python scripts/exp009_fm_patterns.py pack       # data/colab/exp009_inputs.zip for Google Drive
    python scripts/exp009_fm_patterns.py embed --models main|thor|olmoearth|<names>    # GPU (Colab)
    python scripts/exp009_fm_patterns.py analyze    # k-means vs every reference, lean index
120 m stage (high Andes ≥ 3000 m; sub-classes such as bofedal / wet / shrub páramo):
    python scripts/exp009_fm_patterns.py dense --models main|thor|olmoearth|<names>    # GPU (Colab)
    python scripts/exp009_fm_patterns.py fine_refs  # references at every 120 m cell (Mac)
    python scripts/exp009_fm_patterns.py atlas      # fine clusters + Ward tree + profile of every cluster

Config: experiments/exp009_fm_patterns_andes/experiment.yaml. sites / hls / s2 / refs / fine_refs run on the
Mac (Earth Engine, national shapefiles); embed / dense on Colab (one Python environment per model family).

EXP009b (--config experiments/exp009b_fm_radar_seasons/experiment.yaml): same sites and references
(`inherit` copies them from EXP009), seasons per place from a rainfall climatology, Sentinel-1 radar added:
    python scripts/exp009_fm_patterns.py inherit  --config <exp009b>   # grids, masks, references from EXP009
    python scripts/exp009_fm_patterns.py climate  --config <exp009b>   # TerraClimate 1991–2020 rainfall
    python scripts/exp009_fm_patterns.py seasons  --config <exp009b>   # driest / wettest windows per block
    python scripts/exp009_fm_patterns.py s1       --config <exp009b>   # Sentinel-1 RTC VV, VH (dB), 10 m
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "experiments/exp009_fm_patterns_andes/experiment.yaml"
sys.path.insert(0, str(REPO_ROOT / "src"))


def load_yaml(path: Path) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def _load_script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_cfg(
    inputs: str | None = None, out: str | None = None, year: int | None = None, config: str | None = None
) -> dict:
    """Experiment config; ``year`` = imagery period other than the base year (outputs get a ``_y<year>``
    suffix, references stay those of the base year); ``config`` = another experiment file (EXP009b)."""
    path = Path(config) if config else CFG_PATH
    cfg = load_yaml(path if path.is_absolute() else REPO_ROOT / path)
    cfg.setdefault("seasons", {"mode": "fixed"})
    cfg["base_year"] = cfg["year"]
    if year:
        cfg["year"] = int(year)
    cfg["out"] = Path(out).expanduser() if out else REPO_ROOT / cfg["output_dir"]
    cfg["inputs"] = Path(inputs).expanduser() if inputs else cfg["out"]
    cfg["out"].mkdir(parents=True, exist_ok=True)
    return cfg


def period_mask(cfg: dict, d, col: str) -> np.ndarray:
    """Rows of ``d`` whose reference ``col`` represents a year close enough to the base imagery year."""
    from bridge_lc.evaluation.period import in_period, reference_years

    pc = cfg["period"]
    if col not in pc["targets"]:
        return np.ones(len(d), bool)
    get = lambda c: d[c].to_numpy() if c in d else None  # noqa: E731
    y, k = reference_years(
        col,
        d.country.to_numpy(),
        pc["sources"],
        pc["targets"],
        get("grp_nat"),
        get("grp_lc"),
        get("grp_eco"),
        imagery_year=cfg["base_year"],
    )
    return in_period(y, k, cfg["base_year"], pc["max_gap_years"])


def ysuf(cfg: dict, year: int | None = None) -> str:
    y = year or cfg["year"]
    return "" if y == cfg["base_year"] else f"_y{y}"


def emb_path(cfg: dict, sid: str, name: str, year: int | None = None) -> Path:
    return cfg["out"] / sid / f"emb_{name}{ysuf(cfg, year)}.npz"


def dense_path(cfg: dict, sid: str, name: str, k: int, year: int | None = None) -> Path:
    return cfg["out"] / "fine" / sid / f"dense_{name}{ysuf(cfg, year)}_s{k}.npz"


def hls_path(cfg: dict, sid: str, year: int | None = None) -> Path:
    return site_in(cfg, sid) / f"hls_{year or cfg['year']}.tif"


def olmo_dates(cfg: dict, sid: str | None = None) -> list:
    """OlmoEarth input dates (day, month 0–11, year) in the imagery year being processed. Climatology seasons:
    middle of the site's most common driest / wettest window (one timestamp per site and season)."""
    if sid is not None and cfg["seasons"]["mode"] == "climatology" and seasons_path(cfg, sid).exists():
        from collections import Counter

        from bridge_lc.data.seasons import window_mid

        t = season_table(cfg, sid)
        n = t["window_months"]
        return [
            window_mid(Counter(w[ss] for w in t["blocks"].values()).most_common(1)[0][0], n, cfg["year"])
            for ss in cfg["hls"]["seasons"]
        ]
    return [[d, m, cfg["year"]] for d, m, _ in cfg["olmoearth"]["dates"]]


def site_in(cfg: dict, sid: str) -> Path:
    return cfg["inputs"] / sid


def site_out(cfg: dict, sid: str) -> Path:
    d = cfg["out"] / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- sites
def utm_epsg(lon: float, lat: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def site_grid(cfg: dict, site: dict) -> dict:
    """UTM grid of a site: 30 m pixels, extent snapped to the 480 m patch grid (sizes multiples of 16 px)."""
    from pyproj import Transformer

    P = cfg["patch_px"] * cfg["hls"]["resolution_m"]  # 480 m
    if site["kind"] == "transect":
        lon0, lon1 = site["lon"]
        lat = site["lat"]
        epsg = utm_epsg((lon0 + lon1) / 2, lat)
        tr = Transformer.from_crs(4326, epsg, always_xy=True)
        xa, yc = tr.transform(lon0, lat)
        xb, _ = tr.transform(lon1, lat)
        half = cfg["transect_height_px"] * cfg["hls"]["resolution_m"] / 2
        yc = round(yc / P) * P
        x0, x1, y0, y1 = np.floor(xa / P) * P, np.ceil(xb / P) * P, yc - half, yc + half
    else:
        w, s, e, n = site["bbox"]
        epsg = utm_epsg((w + e) / 2, (s + n) / 2)
        tr = Transformer.from_crs(4326, epsg, always_xy=True)
        xs, ys = tr.transform([w, e, w, e], [s, s, n, n])
        x0, x1 = np.floor(min(xs) / P) * P, np.ceil(max(xs) / P) * P
        y0, y1 = np.floor(min(ys) / P) * P, np.ceil(max(ys) / P) * P
    res = cfg["hls"]["resolution_m"]
    return {
        "id": site["id"],
        "crs": f"EPSG:{epsg}",
        "x0": float(x0),
        "y1": float(y1),
        "res": res,
        "H": int(round((y1 - y0) / res)),
        "W": int(round((x1 - x0) / res)),
    }


def load_grid(cfg: dict, sid: str) -> dict:
    return json.loads((site_in(cfg, sid) / "grid.json").read_text())


def patch_centres(cfg: dict, g: dict):
    """Patch rows / cols and centre coordinates (site CRS and lon/lat) of the 480 m grid."""
    from pyproj import Transformer

    P = cfg["patch_px"]
    gh, gw = g["H"] // P, g["W"] // P
    r, c = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    r, c = r.ravel(), c.ravel()
    x = g["x0"] + (c + 0.5) * P * g["res"]
    y = g["y1"] - (r + 0.5) * P * g["res"]
    lon, lat = Transformer.from_crs(g["crs"], 4326, always_xy=True).transform(x, y)
    return r, c, x, y, np.asarray(lon), np.asarray(lat)


def zone_flags(cfg: dict, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import rasterio

    with rasterio.open(REPO_ROOT / cfg["dem"]) as src:
        z = np.array([v[0] for v in src.sample(zip(lon, lat, strict=True))], "float32")
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
    return z, np.nan_to_num(z, nan=-1) >= cfg["min_elevation_m"]


def step_sites(cfg: dict) -> None:
    import pandas as pd

    rows = []
    for site in cfg["sites"]:
        g = site_grid(cfg, site)
        d = site_out(cfg, site["id"])
        (d / "grid.json").write_text(json.dumps(g, indent=1))
        r, c, _, _, lon, lat = patch_centres(cfg, g)
        elev, inz = zone_flags(cfg, lon, lat)
        P = cfg["patch_px"]
        for name, flag in (
            ("zone", inz),
            ("high", np.nan_to_num(elev, nan=-1) >= cfg["fine"]["min_elevation_m"]),
        ):
            m = np.zeros((g["H"] // P, g["W"] // P), bool)  # patch masks: imagery blocks outside are skipped
            m[r, c] = flag
            np.save(d / f"{name}.npy", m)
        npx = g["H"] * g["W"]
        rows.append(
            {
                "site": site["id"],
                "crs": g["crs"],
                "km": f"{g['W'] * g['res'] / 1000:.0f} × {g['H'] * g['res'] / 1000:.1f}",
                "patches": inz.size,
                "patches_in_zone": int(inz.sum()),
                "hls_MB": round(npx * 12 * 2 / 1e6),
                "s2_MB": round(npx * 9 * 24 * 2 / 1e6),
            }
        )
    t = pd.DataFrame(rows)
    t.to_csv(cfg["out"] / "sites.csv", index=False)
    print(t.to_string(index=False))
    print(
        f"total: {t.patches_in_zone.sum()} patches in zone, HLS ≈ {t.hls_MB.sum() / 1000:.1f} GB, "
        f"S2 ≈ {t.s2_MB.sum() / 1000:.1f} GB (uncompressed; tiles below the zone are skipped)"
    )


# --------------------------------------------------------------------------- imagery (STAC, Colab)
def season_dates(cfg: dict, season: str) -> tuple[str, str]:
    s, e = cfg["hls"]["seasons"][season]
    y = cfg["year"]
    return (f"{y - 1 if s > e else y}-{s}", f"{y}-{e}")


def climate_path(cfg: dict) -> Path:
    return cfg["inputs"] / "climate" / "ppt_monthly.tif"


def seasons_path(cfg: dict, sid: str) -> Path:
    return site_in(cfg, sid) / "seasons.json"


_SEASON_TABLES: dict = {}


def season_table(cfg: dict, sid: str) -> dict:
    p = seasons_path(cfg, sid)
    if p not in _SEASON_TABLES:
        _SEASON_TABLES[p] = json.loads(p.read_text())
    return _SEASON_TABLES[p]


def block_dates(cfg: dict, g: dict, b) -> dict[str, tuple[str, str]]:
    """{season: (start, end)} for one imagery block. Fixed mode: config dates (EXP009). Climatology mode: the
    windows of the HLS block (30 m grid, ``block_px``) holding this block's centre, so HLS, Sentinel-2 and
    Sentinel-1 blocks at the same place get the same months."""
    seasons = list(cfg["hls"]["seasons"])
    if cfg["seasons"]["mode"] != "climatology":
        return {ss: season_dates(cfg, ss) for ss in seasons}
    from bridge_lc.data.seasons import window_dates

    t = season_table(cfg, g["id"])
    size = t["block_px"] * cfg["hls"]["resolution_m"]
    cx = b.affine.c + b.shape[1] * b.affine.a / 2
    cy = b.affine.f + b.shape[0] * b.affine.e / 2
    r, c = int((g["y1"] - cy) // size), int((cx - g["x0"]) // size)
    w = t["blocks"].get(f"{r}_{c}")
    if w is None:  # centre outside the table (edge rounding): nearest block
        k = min(t["blocks"], key=lambda q: (int(q.split("_")[0]) - r) ** 2 + (int(q.split("_")[1]) - c) ** 2)
        w = t["blocks"][k]
    return {ss: window_dates(w[ss], t["window_months"], cfg["year"]) for ss in seasons}


def in_window(items: list, start: str, end: str) -> list:
    """Items acquired between ``start`` and ``end`` (ISO dates, inclusive)."""
    s, e = np.datetime64(start), np.datetime64(end) + np.timedelta64(1, "D")
    out = []
    for it in items:
        dt = it.datetime or it.properties.get("start_datetime")
        t = np.datetime64(str(dt)[:19])
        if s <= t < e:
            out.append(it)
    return out


def site_bounds(cfg: dict, only=None, margin: float = 0.5) -> tuple[float, float, float, float]:
    """(west, south, east, north) of all selected sites, degrees, with a margin."""
    ws, ss, es, ns = [], [], [], []
    for site in selected(cfg, only):
        if "bbox" in site:
            w, s, e, n = site["bbox"]
        else:
            h = cfg["transect_height_px"] * cfg["hls"]["resolution_m"] / 111_000 / 2
            w, e = site["lon"]
            s, n = site["lat"] - h, site["lat"] + h
        ws.append(w)
        ss.append(s)
        es.append(e)
        ns.append(n)
    return min(ws) - margin, min(ss) - margin, max(es) + margin, max(ns) + margin


def step_climate(cfg: dict, only=None) -> None:
    """Monthly rainfall climatology (TerraClimate, mean of the configured years) over all sites → GeoTIFF.
    THREDDS NetCDF subset service, one file per year (the server's 1991–2020 climatology file returned fill
    values for 11 of 12 months on 2026-12-02, so the yearly files are averaged here)."""
    import tempfile
    import urllib.request

    import rasterio
    import xarray as xr
    from rasterio.transform import from_origin

    sc = cfg["seasons"]
    out = climate_path(cfg)
    if out.exists():
        print(f"{out} exists, skipping")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    w, s, e, n = site_bounds(cfg)
    y0, y1 = sc["climatology_years"]
    acc, lat, lon, k = None, None, None, 0
    for y in range(y0, y1 + 1):
        url = (
            sc["source_url"].format(year=y)
            + f"?var=ppt&north={n:.3f}&south={s:.3f}&west={w:.3f}&east={e:.3f}"
            "&horizStride=1&temporal=all&accept=netcdf"
        )
        for a in range(4):
            try:
                with tempfile.NamedTemporaryFile(suffix=".nc") as tf:
                    tf.write(urllib.request.urlopen(url, timeout=300).read())
                    tf.flush()
                    with xr.open_dataset(tf.name) as ds:
                        p = ds["ppt"].values.astype("float64")  # (12, lat, lon), mm / month
                        lat, lon = ds["lat"].values, ds["lon"].values
                break
            except Exception as ex:  # noqa: BLE001 - THREDDS times out now and then
                if a == 3:
                    raise
                print(f"    {y}: retry {a + 1} ({str(ex)[:80]})", flush=True)
                time.sleep(20 * (a + 1))
        if p.shape[0] != 12:
            sys.exit(f"TerraClimate {y}: {p.shape[0]} months, expected 12")
        acc = p if acc is None else acc + p
        k += 1
        print(f"    TerraClimate {y}: {p.shape[1]} × {p.shape[2]} cells", flush=True)
    m = (acc / k).astype("float32")
    if lat[0] < lat[-1]:  # rows north → south
        m, lat = m[:, ::-1], lat[::-1]
    res = float(abs(lon[1] - lon[0]))
    tr = from_origin(float(lon[0]) - res / 2, float(lat[0]) + res / 2, res, res)
    prof = dict(
        driver="GTiff",
        height=m.shape[1],
        width=m.shape[2],
        count=12,
        dtype="float32",
        crs="EPSG:4326",
        transform=tr,
        nodata=np.nan,
        compress="deflate",
    )
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(np.where(np.isfinite(m), m, np.nan))
        dst.descriptions = tuple(f"ppt_{mm:02d}" for mm in range(1, 13))
        dst.update_tags(source=sc["source_url"], years=f"{y0}-{y1}", units="mm/month")
    print(f"→ {out} (mean of {k} years)")


def station_monthly(path: Path, min_complete: float) -> np.ndarray | None:
    """Monthly precipitation file (Organized_Database layout: datetime, n_expected, precipitation,
    precipitation_n_obs) → (12, 2): mean and number of years per calendar month, counting only months at
    least ``min_complete`` complete."""
    import pandas as pd

    t = pd.read_csv(path)
    if "precipitation" not in t or "precipitation_n_obs" not in t:
        return None
    ok = t.precipitation.notna() & (t.precipitation_n_obs >= min_complete * t.n_expected)
    t = t[ok]
    if t.empty:
        return None
    m = pd.to_datetime(t.datetime).dt.month - 1
    return t.groupby(m).precipitation.agg(["mean", "count"]).reindex(range(12)).to_numpy()


def site_gauges(cfg: dict, g: dict, size: float) -> list[dict]:
    """Rain gauges inside a site grid with a usable monthly climatology, each with its HLS block key
    (``size`` m blocks). Sources and rules: ``seasons.stations`` (local Organized_Database)."""
    import pandas as pd
    from pyproj import Transformer

    sc = cfg["seasons"]["stations"]
    root = Path(cfg["data_root"]).expanduser()
    if "_gauge_files" not in cfg:
        coords = pd.read_csv(root / sc["coordinates"], dtype={"site_id": str})
        coords = coords[coords.lon_wgs84.notna()].drop_duplicates("site_id").set_index("site_id")
        files = {}
        for country in sc["countries"]:
            for d in sorted((root / country / "Insitu_Observations" / "monthly").glob("*")):
                sid = d.name.removesuffix("_precipitation")
                rank = {k: i for i, k in enumerate(sc["prefer"])}
                cands = sorted(
                    d.glob("*.csv"), key=lambda q: min([v for k, v in rank.items() if k in q.name] or [9])
                )
                if cands and sid in coords.index:
                    files[sid] = (country, cands)
        cfg["_gauge_files"], cfg["_gauge_coords"] = files, coords
    files, coords = cfg["_gauge_files"], cfg["_gauge_coords"]
    to_utm = Transformer.from_crs("EPSG:4326", g["crs"], always_xy=True)
    H, W = g["H"] * g["res"], g["W"] * g["res"]
    out = []
    for sid, (country, cands) in files.items():
        lon, lat = coords.at[sid, "lon_wgs84"], coords.at[sid, "lat_wgs84"]
        x, y = to_utm.transform(lon, lat)
        if not (g["x0"] <= x < g["x0"] + W and g["y1"] - H < y <= g["y1"]):
            continue
        for p in cands:
            mc = station_monthly(p, sc["min_complete"])
            if mc is not None and (mc[:, 1] >= sc["min_years_per_month"]).all():
                break
        else:
            continue
        out.append(
            {
                "station": sid,
                "country": country,
                "file": p.name,
                "lon": lon,
                "lat": lat,
                "elev_m": coords.at[sid, "altitude_m"],
                "block": f"{int((g['y1'] - y) // size)}_{int((x - g['x0']) // size)}",
                "years_min": int(mc[:, 1].min()),
                "monthly": mc[:, 0],
            }
        )
    return out


def step_seasons(cfg: dict, only=None) -> None:
    """Driest / wettest ``window_months`` window per HLS imagery block of every site → <site>/seasons.json,
    seasons_blocks.csv. TerraClimate (≈ 4 km) averaged over the block; where rain gauges with a usable
    climatology lie inside the block (``seasons.stations``, local data) their mean normalised monthly profile
    decides instead: on 2026-12-02 TerraClimate missed the Amazon-side regime east of Antisana (gauges M5021–
    M5025: wettest May–Aug, driest Sep–Dec; TerraClimate Feb–May / Jun–Sep there)."""
    import pandas as pd
    import rasterio
    from odc.geo.geobox import GeoboxTiles
    from rasterio.windows import from_bounds

    from bridge_lc.data.seasons import season_windows, window_label

    sc = cfg["seasons"]
    n, bp = sc["window_months"], cfg["imagery"]["block_px"]
    use_gauges = sc.get("stations", {}).get("override", False)
    rows = []
    with rasterio.open(climate_path(cfg)) as f:
        ppt = f.read().astype("float64")
        for site in selected(cfg, only):
            g = load_grid(cfg, site["id"])
            tiles = GeoboxTiles(grid_box(cfg, g, cfg["hls"]["resolution_m"]), (bp, bp))
            gauges = site_gauges(cfg, g, bp * cfg["hls"]["resolution_m"]) if use_gauges else []
            table, table_tc, source = {}, {}, {}
            for ix in np.ndindex(*tiles.shape):
                bb = tiles[ix].extent.to_crs("EPSG:4326").boundingbox
                win = from_bounds(bb.left, bb.bottom, bb.right, bb.top, f.transform)
                r0, c0 = max(int(np.floor(win.row_off)), 0), max(int(np.floor(win.col_off)), 0)
                r1 = max(r0 + 1, int(np.ceil(win.row_off + win.height)))
                c1 = max(c0 + 1, int(np.ceil(win.col_off + win.width)))
                with np.errstate(all="ignore"):
                    m = np.nanmean(ppt[:, r0:r1, c0:c1], axis=(1, 2))
                if not np.isfinite(m).all():
                    continue
                key = f"{ix[0]}_{ix[1]}"
                table_tc[key] = season_windows(m, n)
                gb = [q["monthly"] / q["monthly"].sum() for q in gauges if q["block"] == key]
                if len(gb) >= sc.get("stations", {}).get("min_gauges", 1):
                    table[key], source[key] = season_windows(np.mean(gb, axis=0), n), f"gauges ({len(gb)})"
                else:
                    table[key], source[key] = table_tc[key], "terraclimate"
                rows.append(
                    {
                        "site": site["id"],
                        "block": key,
                        "lon": (bb.left + bb.right) / 2,
                        "lat": (bb.bottom + bb.top) / 2,
                        "annual_mm_terraclimate": float(m.sum()),
                        **{f"ppt_{mm + 1:02d}": round(float(m[mm]), 1) for mm in range(12)},
                        "terraclimate_dry": window_label(table_tc[key]["dry"], n),
                        "terraclimate_wet": window_label(table_tc[key]["wet"], n),
                        "dry": window_label(table[key]["dry"], n),
                        "wet": window_label(table[key]["wet"], n),
                        "source": source[key],
                    }
                )
            if not table:
                sys.exit(f"[{site['id']}] no climatology cells under the site")
            seasons_path(cfg, site["id"]).write_text(
                json.dumps(
                    {
                        "window_months": n,
                        "block_px": bp,
                        "blocks": table,
                        "blocks_terraclimate": table_tc,
                        "source": source,
                    },
                    indent=1,
                )
            )
            _SEASON_TABLES.pop(seasons_path(cfg, site["id"]), None)
            t = pd.DataFrame([r for r in rows if r["site"] == site["id"]])
            combos = (t.dry + " / " + t.wet).value_counts().to_dict()
            ng = int((t.source != "terraclimate").sum())
            print(f"[{site['id']}] {len(table)} blocks ({ng} set by gauges), dry / wet: {combos}", flush=True)
    pd.DataFrame(rows).to_csv(cfg["out"] / "seasons_blocks.csv", index=False)


def step_season_check(cfg: dict, only=None) -> None:
    """Rain gauges vs TerraClimate windows: every gauge inside a site gets its own driest / wettest windows,
    compared with TerraClimate's for its block. → season_check.csv and a summary per site. (Blocks with gauges
    take the gauges' windows in `seasons`; this shows how far TerraClimate alone is off.)"""
    import pandas as pd

    from bridge_lc.data.seasons import season_windows, window_label

    n = cfg["seasons"]["window_months"]
    rows = []
    for site in selected(cfg, only):
        g = load_grid(cfg, site["id"])
        t = season_table(cfg, site["id"])
        tc = t.get("blocks_terraclimate", t["blocks"])
        for q in site_gauges(cfg, g, t["block_px"] * cfg["hls"]["resolution_m"]):
            if q["block"] not in tc:
                continue
            w, b = season_windows(q["monthly"], n), tc[q["block"]]
            off = {ss: int(min((w[ss] - b[ss]) % 12, (b[ss] - w[ss]) % 12)) for ss in ("dry", "wet")}
            rows.append(
                {
                    "site": site["id"],
                    **{k: v for k, v in q.items() if k != "monthly"},
                    "annual_mm": round(float(q["monthly"].sum())),
                    "station_dry": window_label(w["dry"], n),
                    "station_wet": window_label(w["wet"], n),
                    "terraclimate_dry": window_label(b["dry"], n),
                    "terraclimate_wet": window_label(b["wet"], n),
                    "dry_offset_months": off["dry"],
                    "wet_offset_months": off["wet"],
                }
            )
    r = pd.DataFrame(rows)
    r.to_csv(cfg["out"] / "season_check.csv", index=False)
    if r.empty:
        print("no station with enough monthly precipitation inside the sites")
        return
    for ss in ("dry", "wet"):
        r[f"{ss}_within1"] = r[f"{ss}_offset_months"] <= 1
    s = r.groupby("site").agg(
        stations=("station", "size"),
        dry_same=("dry_offset_months", lambda v: (v == 0).mean()),
        dry_within1=("dry_within1", "mean"),
        wet_same=("wet_offset_months", lambda v: (v == 0).mean()),
        wet_within1=("wet_within1", "mean"),
    )
    print("Gauges vs TerraClimate windows (share of gauges: same start month / within one month)")
    print(s.round(2).to_string())
    print(
        f"all: {len(r)} gauges; ≤ 1 month off: dry {r.dry_within1.mean():.2f}, wet {r.wet_within1.mean():.2f}"
    )


def step_inherit(cfg: dict, only=None) -> None:
    """Copy grids, masks and reference tables of the parent experiment (same sites and references)."""
    import shutil

    src = REPO_ROOT / cfg["inherit_from"]
    files = ["patches.parquet", "sites.csv", "points.parquet", "fine/cells.parquet"]
    for site in selected(cfg, only):
        files += [
            f"{site['id']}/{n}"
            for n in (
                "grid.json",
                "zone.npy",
                "high.npy",
                "patches_site.parquet",
                f"worldcover_{cfg['year']}.tif",
            )
        ]
    for rel in files:
        a, b = src / rel, cfg["out"] / rel
        if not a.exists():
            print(f"  {rel}: not in {src}, skipped", flush=True)
            continue
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a, b)
    print(f"→ references and grids copied from {src} to {cfg['out']}")


def selected(cfg: dict, only: list[str] | None) -> list[dict]:
    return [s for s in cfg["sites"] if not only or s["id"] in only]


def grid_box(cfg: dict, g: dict, res: float, seg=None):
    """odc GeoBox of a site (or of a segment, in patch units) at ``res`` m."""
    from affine import Affine
    from odc.geo.geobox import GeoBox

    P = cfg["patch_px"] * g["res"]
    if seg is None:
        x0, y1, h, w = g["x0"], g["y1"], g["H"] * g["res"], g["W"] * g["res"]
    else:
        r0, r1, c0, c1 = seg
        x0, y1, h, w = g["x0"] + c0 * P, g["y1"] - r0 * P, (r1 - r0) * P, (c1 - c0) * P
    return GeoBox((int(round(h / res)), int(round(w / res))), Affine(res, 0, x0, 0, -res, y1), g["crs"])


def earthdata_auth() -> None:
    """Earthdata login for GDAL reads of LP DAAC COGs: ~/.netrc + cookies, applied to every reader thread.
    On Colab, ~/.netrc is written from $EARTHDATA_USERNAME / $EARTHDATA_PASSWORD (Colab secrets). Bearer
    tokens (GDAL_HTTP_HEADERS or GDAL_HTTP_AUTH=BEARER) failed with GDAL 3.10 (tested 2026-11-28)."""
    import os
    import tempfile

    from odc.stac import configure_rio

    netrc = Path.home() / ".netrc"
    if "EARTHDATA_USERNAME" in os.environ and not netrc.exists():
        netrc.write_text(
            f"machine urs.earthdata.nasa.gov login {os.environ['EARTHDATA_USERNAME']} "
            f"password {os.environ['EARTHDATA_PASSWORD']}\n"
        )
        netrc.chmod(0o600)
    if not netrc.exists():
        sys.exit("No Earthdata login: create ~/.netrc or set EARTHDATA_USERNAME / EARTHDATA_PASSWORD")
    jar = str(Path(tempfile.gettempdir()) / f"urs_cookies_{os.getpid()}")
    configure_rio(
        cloud_defaults=True,
        GDAL_HTTP_NETRC="YES",
        GDAL_HTTP_COOKIEFILE=jar,
        GDAL_HTTP_COOKIEJAR=jar,
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="TIF",
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="3",
    )


class EarthdataSigner:
    """``patch_url`` for odc.stac: LP DAAC href → signed CloudFront URL that GDAL reads without a login.

    The Earthdata login (netrc) runs in ``requests``, which follows the URS OAuth redirects reliably;
    GDAL's own netrc handling returned the login page instead of the COG on Colab (GDAL 3.12, 2026-11-28)
    while working on the Mac (GDAL 3.10). Signed URLs are valid for hours; they are cached and renewed
    after ``ttl_s``."""

    def __init__(self, ttl_s: float = 3600.0):
        import threading

        import requests

        self.session = requests.Session()  # trust_env → ~/.netrc on every redirect host (urs.earthdata...)
        self.cache: dict[str, tuple[float, str]] = {}
        self.ttl_s = ttl_s
        self.lock = threading.Lock()

    def __call__(self, href: str) -> str:
        if not href.startswith("https://data.lpdaac.earthdatacloud.nasa.gov/"):
            return href
        now = time.time()
        with self.lock:
            hit = self.cache.get(href)
            if hit and now - hit[0] < self.ttl_s:
                return hit[1]
        for a in range(4):
            try:
                r = self.session.get(href, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
                r.close()
                if r.status_code in (200, 206):
                    with self.lock:
                        self.cache[href] = (now, r.url)
                    return r.url
            except Exception:
                pass
            time.sleep(5 * (a + 1))
        return href  # unsigned: the read fails and is skipped (fail_on_error=False)

    def presign(self, hrefs: list[str], workers: int = 16) -> None:
        """Sign many hrefs in parallel (≈ 2 s each), so the sequential ``patch_url`` calls hit the cache."""
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(self, hrefs))


_SIGNER: EarthdataSigner | None = None


def earthdata_signer() -> EarthdataSigner:
    global _SIGNER
    if _SIGNER is None:
        _SIGNER = EarthdataSigner()
    return _SIGNER


def search_items(cfg: dict, source: str, bbox, start: str, end: str) -> list:
    """STAC items of one season: HLS L30 + S30 (NASA CMR) or Sentinel-2 L2A (Planetary Computer)."""
    from pystac_client import Client

    from bridge_lc.data.stac import CMR_LPCLOUD, PLANETARY_COMPUTER

    def query():
        if source == "hls":
            c = Client.open(CMR_LPCLOUD)
            return [
                it
                for col in cfg["hls"]["stac_collections"].values()
                for it in c.search(collections=[col], bbox=bbox, datetime=f"{start}/{end}").items()
                if it.properties.get("eo:cloud_cover", 0) <= cfg["hls"]["max_scene_cloud_pct"]
            ]
        c = Client.open(PLANETARY_COMPUTER)
        if source == "s1":  # radar: no cloud filter
            return list(
                c.search(
                    collections=[cfg["s1"]["stac_collection"]], bbox=bbox, datetime=f"{start}/{end}"
                ).items()
            )
        q = {"eo:cloud_cover": {"lte": cfg["s2"]["max_scene_cloud_pct"]}}
        return list(
            c.search(
                collections=[cfg["s2"]["stac_collection"]], bbox=bbox, datetime=f"{start}/{end}", query=q
            ).items()
        )

    for a in range(4):
        try:
            return query()
        except Exception as e:  # noqa: BLE001 - CMR / PC searches fail transiently
            if a == 3:
                raise
            print(f"    search retry {a + 1}: {str(e)[:100]}", flush=True)
            time.sleep(15 * (a + 1))
    return []


def block_items(items: list, box) -> list:
    """Items whose footprint intersects a block (lon/lat), so each block reads only what covers it."""
    from shapely.geometry import shape

    poly = box.extent.to_crs("EPSG:4326").geom
    return [it for it in items if it.geometry and shape(it.geometry).intersects(poly)]


def load_hls_block(cfg: dict, items: list, box):
    """(T, 6, h, w) float32 reflectance ×10000, NaN where Fmask flags cloud / adjacent / shadow."""
    from odc.stac import load

    from bridge_lc.data.composites import HLS_BANDS

    h, bad = cfg["hls"], sum(1 << b for b in cfg["hls"]["fmask_bad_bits"])
    out = []
    for product, ids in (("hls_s30", ".S30."), ("hls_l30", ".L30.")):
        its = [it for it in items if ids in it.id]
        if not its:
            continue
        m = HLS_BANDS[product]
        bands = [m[b] for b in h["bands"]] + ["Fmask"]
        earthdata_signer().presign([it.assets[b].href for it in its for b in bands if b in it.assets])
        ds = load(
            its,
            bands=bands,
            geobox=box,
            groupby="id",
            pool=16,
            fail_on_error=False,
            nodata=cfg["imagery"]["fill"],
            patch_url=earthdata_signer(),
        )
        fm = ds["Fmask"].values
        ok = ((fm.astype("int32") & bad) == 0) & (fm != 255)
        a = np.stack([ds[m[b]].values for b in h["bands"]], 1).astype("float32")  # (T, C, h, w)
        a[(a == cfg["imagery"]["fill"]) | ~ok[:, None]] = np.nan
        out.append(a)
    return np.concatenate(out) if out else None


def load_s2_block(cfg: dict, items: list, box):
    """(T, 12, h, w) float32 Sentinel-2 L2A ×10000, NaN outside the kept scene classes (SCL)."""
    import planetary_computer
    from odc.stac import load

    s = cfg["s2"]
    items = sorted(items, key=lambda it: it.properties.get("eo:cloud_cover", 100))[
        : s["max_scenes_per_block"]
    ]
    if not items:
        return None
    ds = load(
        items,
        bands=s["bands"] + ["SCL"],
        geobox=box,
        groupby="solar_day",
        pool=16,
        fail_on_error=False,
        patch_url=planetary_computer.sign,
        resampling={"*": "bilinear", "SCL": "nearest"},
    )
    ok = np.isin(ds["SCL"].values, s["scl_keep"])
    a = np.stack([ds[b].values for b in s["bands"]], 1).astype("float32")
    a[(a <= 0) | ~ok[:, None]] = np.nan
    return a


def load_s1_block(cfg: dict, items: list, box):
    """(T, 2, h, w) float32 Sentinel-1 RTC backscatter (γ⁰, linear power), NaN where missing (layover, shadow,
    no data). Scenes spread evenly over the window when there are more than ``max_scenes_per_block``."""
    import planetary_computer
    from odc.stac import load

    s = cfg["s1"]
    items = sorted(items, key=lambda it: str(it.datetime))
    k = s["max_scenes_per_block"]
    if len(items) > k:
        items = [items[i] for i in np.unique(np.linspace(0, len(items) - 1, k).round().astype(int))]
    if not items:
        return None
    # A failed read is silent with fail_on_error=False and leaves a whole band of a scene empty (seen on the
    # 2026-12-02 smoke test: all VH empty in one window, fine on the rerun). So strict reads with retries, and
    # only as a last resort a lenient read that drops scenes with an empty band.
    for attempt in range(4):
        strict = attempt < 3
        try:
            ds = load(
                items,
                bands=s["bands"],
                geobox=box,
                groupby="solar_day",
                pool=16,
                fail_on_error=strict,
                patch_url=planetary_computer.sign,
                resampling="bilinear",
            )
            break
        except Exception as e:  # noqa: BLE001 - transient HTTP / token errors on Planetary Computer
            print(f"    s1 read retry {attempt + 1}: {str(e)[:100]}", flush=True)
            time.sleep(10 * (attempt + 1))
    a = np.stack([ds[b].values for b in s["bands"]], 1).astype("float32")
    a[~(a > 0)] = np.nan
    has = np.isfinite(a).any(axis=(2, 3))  # (T, bands)
    keep = has.all(1) | ~has.any(1)  # drop scenes where one band read and the other did not
    if not keep.all():
        print(f"    s1: {int((~keep).sum())} scene(s) with an empty band dropped", flush=True)
    return a[keep]


def image_complete(path: Path) -> bool:
    """A composite is complete when the assembled file exists and no block folder / legacy .done remains."""
    return path.exists() and not blocks_dir(path).exists() and not path.with_suffix(".done").exists()


def blocks_dir(path: Path) -> Path:
    return path.with_name(path.stem + "_blocks")


def composite(cfg: dict, source: str, g: dict, box, path: Path, keep_block=None) -> None:
    """Seasonal medians, block by block → int16 GeoTIFF, fill −9999, bands = season × band.
    ``keep_block(box)`` False → block left as fill (outside the zone).

    Drive-safe (2026-11-29): editing one compressed GeoTIFF in place on the Drive mount corrupted tiles
    (ZIPDecode errors). Each finished block is now its own .npy in ``<stem>_blocks/`` (written locally, then
    moved: a block is either complete or absent, so a disconnect loses at most one block); when all blocks
    exist the GeoTIFF is assembled on the local disk and copied to its place in one go."""
    import shutil
    import tempfile

    import rasterio
    from odc.geo.geobox import GeoboxTiles

    sc = cfg[source]
    seasons = list(cfg["hls"]["seasons"])
    names = [f"{ss}_{b}" for ss in seasons for b in sc["bands"]]
    fill = cfg["imagery"]["fill"]
    legacy = path.with_suffix(".done")
    if legacy.exists():  # partial file from the in-place writer: not trusted
        print(f"    {path.name}: partial file from the old writer, starting again", flush=True)
        path.unlink(missing_ok=True)
        legacy.unlink()
    bdir = blocks_dir(path)
    if path.exists() and bdir.exists() and verify_image(path):
        # assembled and verified, but the block folder was not fully removed (Drive mount: rmtree can fail
        # half-way with FileNotFoundError, 2026-12-02): the image is done, only the leftovers go
        shutil.rmtree(bdir, ignore_errors=True)
        print(f"    {path.name}: already assembled, leftover block folder removed", flush=True)
        return
    bdir.mkdir(parents=True, exist_ok=True)
    bp = cfg["imagery"]["block_px"]
    tiles = GeoboxTiles(box, (bp, bp))
    keys = [f"{ix[0]}_{ix[1]}" for ix in np.ndindex(*tiles.shape)]
    have = {q.stem for q in bdir.iterdir() if q.suffix in (".npy", ".skip")}
    todo = [ix for ix, k in zip(np.ndindex(*tiles.shape), keys, strict=True) if k not in have]
    # season windows per block (fixed: same everywhere; climatology: per place), recorded next to the image
    windows = {
        k: block_dates(cfg, g, tiles[ix]) for ix, k in zip(np.ndindex(*tiles.shape), keys, strict=True)
    }
    with open(path.with_name(path.stem + "_seasons.csv"), "w") as fh:
        fh.write("block,season,start,end\n")
        for k, w in windows.items():
            fh.writelines(f"{k},{ss},{a},{b}\n" for ss, (a, b) in w.items())
    if todo:
        ll = box.extent.to_crs("EPSG:4326").boundingbox
        span = {
            ss: (min(w[ss][0] for w in windows.values()), max(w[ss][1] for w in windows.values()))
            for ss in seasons
        }
        items = {
            ss: search_items(cfg, source, (ll.left, ll.bottom, ll.right, ll.top), *span[ss]) for ss in seasons
        }
        print(
            f"    {path.name}: "
            + ", ".join(f"{k} {span[k][0]}…{span[k][1]} {len(v)} items" for k, v in items.items()),
            flush=True,
        )
        print(f"    {len(todo)} of {len(keys)} blocks to do", flush=True)
    loader = {"hls": load_hls_block, "s2": load_s2_block, "s1": load_s1_block}[source]
    t0 = time.time()
    for n, ix in enumerate(todo, 1):
        b = tiles[ix]
        key = f"{ix[0]}_{ix[1]}"
        if keep_block is None or keep_block(b):
            frames = []
            for ss in seasons:
                a = loader(cfg, in_window(block_items(items[ss], b), *windows[key][ss]), b)
                if a is None:
                    frames.append(np.full((len(sc["bands"]), *b.shape), fill, "int16"))
                    continue
                with np.errstate(all="ignore"):
                    m = np.nanmedian(a, axis=0)
                    if source == "s1":  # median of linear power → dB × 100 (int16 keeps 0.01 dB)
                        m = 10 * np.log10(m) * 100
                frames.append(
                    np.where(np.isfinite(m), np.clip(np.round(m), -32000, 32000), fill).astype("int16")
                )
            with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tf:
                np.save(tf, np.concatenate(frames))
            part = bdir / f"{key}.part"
            shutil.copyfile(tf.name, part)  # copy under a temporary name, then rename: never half a block
            Path(tf.name).unlink()
            part.replace(bdir / f"{key}.npy")
        else:
            (bdir / f"{key}.skip").write_text("")
        if n % 10 == 0 or n == len(todo):
            print(f"    {n}/{len(todo)} blocks, {time.time() - t0:.0f} s", flush=True)
    # assemble locally, copy once
    prof = dict(
        driver="GTiff",
        height=box.shape[0],
        width=box.shape[1],
        count=len(names),
        dtype="int16",
        crs=str(box.crs),
        transform=box.affine,
        nodata=fill,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_SAFER",
    )
    with tempfile.TemporaryDirectory() as td:
        local = Path(td) / path.name
        with rasterio.open(local, "w", **prof) as dst:
            dst.descriptions = tuple(names)
            for ix in np.ndindex(*tiles.shape):
                q = bdir / f"{ix[0]}_{ix[1]}.npy"
                if q.exists():
                    a = np.load(q)
                    dst.write(
                        a, window=rasterio.windows.Window(ix[1] * bp, ix[0] * bp, a.shape[2], a.shape[1])
                    )
        tmp = path.with_name(path.stem + ".copying.tif")
        shutil.copyfile(local, tmp)
        tmp.replace(path)
    if not verify_image(path):
        path.unlink()
        sys.exit(f"{path} is corrupt after copying to its place; blocks kept in {bdir}, run again")
    shutil.rmtree(bdir, ignore_errors=True)  # Drive mount: files can vanish under rmtree; image verified
    if bdir.exists():
        print(f"    {bdir.name}: not fully removed (Drive); the next run cleans it up", flush=True)
    print(f"    {path.name} assembled ({path.stat().st_size / 1e6:.0f} MB)", flush=True)


def verify_image(path: Path) -> bool:
    """Decode every internal tile of a GeoTIFF; False if any tile fails (e.g. ZIPDecode error)."""
    import rasterio

    try:
        with rasterio.open(path) as f:
            for _, w in f.block_windows(1):
                f.read(window=w)
        return True
    except Exception as e:  # noqa: BLE001 - any decode / IO error means the file is not usable
        print(f"    {path.name}: {str(e).splitlines()[0][:120]}", flush=True)
        return False


def step_verify(cfg: dict, only=None) -> None:
    """Check every HLS / Sentinel-2 composite; delete corrupt or partial ones so hls / s2 rebuild them."""
    for site in selected(cfg, only):
        for src in ("hls", "s2", "s1"):
            path = site_out(cfg, site["id"]) / f"{src}_{cfg['year']}.tif"
            if not path.exists():
                continue
            if not image_complete(path):
                print(f"[{site['id']}] {path.name}: in progress (blocks folder or old .done), left to {src}")
                continue
            ok = verify_image(path)
            print(f"[{site['id']}] {path.name}: {'OK' if ok else 'CORRUPT, deleted'}", flush=True)
            if not ok:
                path.unlink()


def block_test(cfg: dict, g: dict, mask_name: str):
    """keep_block(box) for `composite`: True if the block overlaps a patch flagged in <mask_name>.npy."""
    mask = np.load(site_in(cfg, g["id"]) / f"{mask_name}.npy")
    P = cfg["patch_px"] * g["res"]

    def test(b) -> bool:
        x0, y1 = b.affine.c, b.affine.f
        c0 = int((x0 - g["x0"]) // P)
        r0 = int((g["y1"] - y1) // P)
        c1 = int(np.ceil((x0 + b.shape[1] * b.affine.a - g["x0"]) / P))
        r1 = int(np.ceil((g["y1"] - (y1 + b.shape[0] * b.affine.e)) / P))
        return bool(mask[max(r0, 0) : r1, max(c0, 0) : c1].any())

    return test


def step_hls(cfg: dict, only=None) -> None:
    earthdata_auth()
    for site in selected(cfg, only):
        g = load_grid(cfg, site["id"])
        path = site_out(cfg, site["id"]) / f"hls_{cfg['year']}.tif"
        if image_complete(path):
            print(f"[{site['id']}] {path.name} complete, skipping")
            continue
        print(f"[{site['id']}] HLS {cfg['year']}", flush=True)
        composite(
            cfg, "hls", g, grid_box(cfg, g, cfg["hls"]["resolution_m"]), path, block_test(cfg, g, "zone")
        )


def step_s2(cfg: dict, only=None) -> None:
    _step_10m(cfg, "s2", only)


def step_s1(cfg: dict, only=None) -> None:
    if "s1" not in cfg:
        sys.exit("no `s1` section in this config (EXP009b adds Sentinel-1)")
    _step_10m(cfg, "s1", only)


def _step_10m(cfg: dict, source: str, only=None) -> None:
    """Sentinel-2 or Sentinel-1 seasonal medians at 10 m on the site grid (zone blocks only)."""
    sc = cfg[source]
    keep = None if sc["sites"] == "all" else set(sc["sites"])
    label = {"s2": "Sentinel-2", "s1": "Sentinel-1"}[source]
    for site in selected(cfg, only):
        if keep is not None and site["id"] not in keep:
            continue
        g = load_grid(cfg, site["id"])
        path = site_out(cfg, site["id"]) / f"{source}_{cfg['year']}.tif"
        if image_complete(path):
            print(f"[{site['id']}] {path.name} complete, skipping")
            continue
        print(f"[{site['id']}] {label} {cfg['year']}", flush=True)
        composite(cfg, source, g, grid_box(cfg, g, sc["resolution_m"]), path, block_test(cfg, g, "zone"))


# --------------------------------------------------------------------------- references
def sample_raster(path: Path, lon: np.ndarray, lat: np.ndarray, nodata=255) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        v = np.array([s[0] for s in src.sample(zip(lon, lat, strict=True))]).astype("int32")  # uint8 wraps
        nd = src.nodata if src.nodata is not None else nodata
    return np.where((v == nd) | (v == 255), -1, v).astype("int16")  # 255 = no data in the IGBP maps


def worldcover_site(cfg: dict, g: dict) -> np.ndarray:
    """ESA WorldCover 2020 (Planetary Computer) on the site grid at 10 m, uint8 classes (0 = no data);
    cached as <site>/worldcover_<year>.tif."""
    import rasterio

    path = site_out(cfg, g["id"]) / f"worldcover_{cfg['year']}.tif"
    if path.exists():
        with rasterio.open(path) as f:
            return f.read(1)
    import planetary_computer
    from odc.stac import load
    from pystac_client import Client

    from bridge_lc.data.stac import PLANETARY_COMPUTER

    wc = cfg["references"]["worldcover"]
    box = grid_box(cfg, g, wc["resolution_m"])
    ll = box.extent.to_crs("EPSG:4326").boundingbox
    items = list(
        Client.open(PLANETARY_COMPUTER)
        .search(
            collections=[wc["stac_collection"]],
            bbox=(ll.left, ll.bottom, ll.right, ll.top),
            datetime=wc["datetime"],
        )
        .items()
    )
    ds = load(
        items,
        bands=["map"],
        geobox=box,
        groupby="solar_day",
        patch_url=planetary_computer.sign,
        resampling="nearest",
        pool=16,
        chunks={"x": 4096, "y": 4096},
    )
    a = ds["map"].max("time").values.astype("uint8")  # tiles do not overlap; max merges them
    prof = dict(
        driver="GTiff",
        height=a.shape[0],
        width=a.shape[1],
        count=1,
        dtype="uint8",
        crs=g["crs"],
        transform=box.affine,
        nodata=0,
        compress="deflate",
        tiled=True,
    )
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(a, 1)
    print(f"    WorldCover: {len(items)} tiles → {path.name}", flush=True)
    return a


def class_fractions(wc: np.ndarray, block: int, classes) -> dict[int, np.ndarray]:
    """Share (%) of each class in block × block windows of a 10 m class map (no-data pixels excluded)."""
    H, W = (wc.shape[0] // block) * block, (wc.shape[1] // block) * block
    a = wc[:H, :W].reshape(H // block, block, W // block, block)
    n = (a > 0).sum(axis=(1, 3)).astype("float32")
    with np.errstate(all="ignore"):
        return {int(c): np.where(n > 0, (a == int(c)).sum(axis=(1, 3)) / n * 100, -1) for c in classes}


def worldcover_patch(cfg: dict, g: dict) -> dict[str, np.ndarray]:
    """WorldCover 2020 on the 480 m patch grid: majority class, snow / ice and tree fractions (%)."""
    wc = cfg["references"]["worldcover"]
    block = cfg["patch_px"] * g["res"] // wc["resolution_m"]
    classes = list(cfg["fine"]["worldcover_classes"])
    fr = class_fractions(worldcover_site(cfg, g), int(block), classes)
    stack = np.stack([fr[c] for c in classes])
    mode = np.where(stack.max(0) >= 0, np.array(classes)[stack.argmax(0)], -1)
    return {
        "wc_mode": mode.astype("float32"),
        "wc_snow": fr[wc["snow_class"]],
        "wc_tree": fr[wc["tree_class"]],
    }


def national_groups(cfg: dict, pts, tag: str = "patches"):
    """EXP006 extraction and grouping at point locations → groups, raw ecosystem labels, wetland flags."""
    import geopandas as gpd

    E6 = _load_script("exp006", "exp006_glance_andes.py")
    c6 = load_yaml(REPO_ROOT / cfg["references"]["national"]["exp006_config"])
    c6["root"] = Path(c6["data_root"]).expanduser()
    tmp = cfg["out"] / f"national_{tag}"
    tmp.mkdir(exist_ok=True)
    c6["out"] = tmp
    ctry = gpd.read_file(REPO_ROOT / c6["output_dir"] / "countries.gpkg")
    g = gpd.sjoin(pts[["geometry"]], ctry, how="left", predicate="within")
    g = g[~g.index.duplicated(keep="first")].drop(columns="index_right")
    g["in_zone"] = g.country.notna()
    (tmp / "points_national.parquet").unlink(missing_ok=True)
    g.to_parquet(tmp / "points.parquet")
    E6.step_extract(c6)
    gn = gpd.read_parquet(tmp / "points_national.parquet")
    for eds in c6["land_cover"].values():  # editions of countries without points: empty columns
        for ed in eds or []:
            for part in ("l1", "l2", "l3", "label"):
                if f"lc{ed['year']}_{part}" not in gn:
                    gn[f"lc{ed['year']}_{part}"] = None
    G = E6.load_groups(c6)
    G["compare_edition"] = cfg["references"]["national"]["compare_edition"]
    cols = E6.national_columns(gn, c6, G)
    keep = ["grp_nat", "grp_lc", "grp_eco", "wet_flag", "high_andean_forest"]
    res = cols[keep].assign(country=gn.country)
    # raw national labels: the detail needed to name sub-classes (flooded / shrub páramo, bofedal, peat …)
    eco = None
    for c in ("eco_maate_ecosistemas", "eco_ideam_eco_2024", "eco_minam_eco_2018", "eco_per"):
        if c in gn:
            eco = gn[c] if eco is None else eco.fillna(gn[c])
    res["eco_label"] = eco
    raw = {
        "eco_ideam_paramo_cover_25k": "col_paramo25k_label",
        "bofedal_inv": "bofedal_inv",
        "bofedal_dist_m": "bofedal_dist_m",
        "ramsar": "ramsar",
        "soil_cover": "soil_cover",
    }
    for a, b in raw.items():
        if a in gn:
            res[b] = gn[a]
    return res.reindex(pts.index)


def step_refs(cfg: dict, only=None) -> None:
    import geopandas as gpd
    import pandas as pd

    F = _load_script("fig7", "fig_exp007_maps.py")
    rf = cfg["references"]
    parts = []
    for site in selected(cfg, only):
        sid = site["id"]
        path = site_out(cfg, sid) / "patches_site.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path))
            print(f"[{sid}] references exist")
            continue
        g = load_grid(cfg, sid)
        r, c, x, y, lon, lat = patch_centres(cfg, g)
        elev, inz = zone_flags(cfg, lon, lat)
        d = pd.DataFrame(
            {
                "site": sid,
                "r": r,
                "c": c,
                "x": x,
                "y": y,
                "lon": lon,
                "lat": lat,
                "elev": elev,
                "in_zone": inz,
            }
        )
        for name, tmpl in rf["modis"].items():
            d[name] = sample_raster(REPO_ROOT / tmpl.format(year=cfg["year"]), lon, lat)
        for name, (a, b) in rf["disagreement"].items():
            off, reb = d[a].to_numpy(), d[b].to_numpy()
            nd = (off < 0) | (reb < 0)
            dc = F.diff_class(np.where(nd, 255, off), np.where(nd, 255, reb))
            d[f"dis_{name}"] = np.where(dc == 255, -1, dc).astype("int8")
        wc = worldcover_patch(cfg, g)
        for b, a in wc.items():
            d[b] = a[r, c]
        d["worldcover"] = d.wc_mode.astype("int16")
        print(f"[{sid}] MODIS + WorldCover: {len(d)} patches, {inz.sum()} in zone", flush=True)
        parts.append(d)
        d.to_parquet(path)
    allp = pd.concat(parts, ignore_index=True)
    pts = gpd.GeoDataFrame(allp[["site"]], geometry=gpd.points_from_xy(allp.lon, allp.lat), crs=4326)
    z = allp.in_zone.to_numpy()
    nat = national_groups(cfg, pts[z])
    allp = allp.join(nat)
    allp.to_parquet(cfg["out"] / "patches.parquet")
    print(f"→ patches.parquet: {len(allp)} patches, {z.sum()} in zone")
    zz = allp[z]
    for col in ("grp_nat", "igbp_official", "dis_run2p"):
        print(f"\n{col} (in zone, % of patches)")
        print((zz[col].value_counts(normalize=True) * 100).round(1).head(16).to_string())


# --------------------------------------------------------------------------- local points
def locate_points(cfg: dict, lon: np.ndarray, lat: np.ndarray, sid: str):
    """Site grid position of points: x, y, patch (r, c), high-Andes segment, 120 m cell (i, j); −1 outside."""
    from pyproj import Transformer

    g = load_grid(cfg, sid)
    x, y = Transformer.from_crs(4326, g["crs"], always_xy=True).transform(lon, lat)
    x, y = np.asarray(x), np.asarray(y)
    pm = cfg["patch_px"] * g["res"]
    r = np.floor((g["y1"] - y) / pm).astype(int)
    c = np.floor((x - g["x0"]) / pm).astype(int)
    inside = (r >= 0) & (c >= 0) & (r < g["H"] // cfg["patch_px"]) & (c < g["W"] // cfg["patch_px"])
    seg = np.full(len(x), -1)
    i = np.full(len(x), -1)
    j = np.full(len(x), -1)
    cm = cfg["fine"]["stride"] * g["res"]
    for k, (r0, r1, c0, c1) in enumerate(g.get("segments", [])):
        m = inside & (r >= r0) & (r < r1) & (c >= c0) & (c < c1) & (seg < 0)
        seg[m] = k
        i[m] = np.floor((g["y1"] - r0 * pm - y[m]) / cm).astype(int)
        j[m] = np.floor((x[m] - g["x0"] - c0 * pm) / cm).astype(int)
    return x, y, np.where(inside, r, -1), np.where(inside, c, -1), seg, i, j


def step_points(cfg: dict, only=None) -> None:
    """Local points (soil survey, GLanCE) on the site grids → points.parquet (Mac: needs local data)."""
    import geopandas as gpd
    import pandas as pd

    pc = cfg["points"]
    root = Path(cfg["data_root"]).expanduser()
    parts = []
    # soil survey: one row per point (top layer), cover class, hydrophysical properties
    s = pc["soil"]
    soil = pd.read_csv(root / s["path"])
    soil = soil[soil.Produndida.astype(str) == s["depth"]].drop_duplicates(s["id"])
    props = {k: pd.to_numeric(soil[v], errors="coerce").to_numpy() for k, v in s["properties"].items()}
    parts.append(
        pd.DataFrame(
            {
                "dataset": "soil",
                "point_id": soil[s["id"]].astype(str).to_numpy(),
                "group": soil[s["group_by"]].astype(str).to_numpy(),
                "label_raw": soil[s["label"]].astype(str).str.strip().to_numpy(),
                "lon": soil.lon_wgs84.to_numpy(),
                "lat": soil.lat_wgs84.to_numpy(),
                **props,
            }
        ).assign(label=lambda t: t.label_raw.map(s["classes"]), year_start=s["year"], year_end=s["year"])
    )
    # GLanCE training points with a segment overlapping the analysis years
    gl = pc["glance"]
    gp = gpd.read_parquet(REPO_ROOT / gl["path"])
    y0, y1 = gl["years"]
    gp = gp[(gp.Start_Year <= y1) & (gp.End_Year >= y0)]
    parts.append(
        pd.DataFrame(
            {
                "dataset": "glance",
                "point_id": gp.Glance_ID.astype(str).to_numpy(),
                "group": gp.country.astype(str).to_numpy(),
                "label_raw": gp.l2.astype(str).to_numpy(),
                "label": gp.l1.astype(str).to_numpy(),
                "year_start": gp.Start_Year.to_numpy(),
                "year_end": gp.End_Year.to_numpy(),
                "lon": gp.geometry.x.to_numpy(),
                "lat": gp.geometry.y.to_numpy(),
            }
        )
    )
    pts = pd.concat(parts, ignore_index=True)
    out = []
    for site in selected(cfg, only):
        x, y, r, c, seg, i, j = locate_points(cfg, pts.lon.to_numpy(), pts.lat.to_numpy(), site["id"])
        m = r >= 0
        if m.any():
            out.append(
                pts[m].assign(site=site["id"], x=x[m], y=y[m], r=r[m], c=c[m], segment=seg[m], i=i[m], j=j[m])
            )
    res = pd.concat(out, ignore_index=True)
    elev, inz = zone_flags(cfg, res.lon.to_numpy(), res.lat.to_numpy())
    res["elev"], res["in_zone"] = elev, inz
    res.to_parquet(cfg["out"] / "points.parquet")
    print("→ points.parquet")
    print(
        res.assign(in_segment=res.segment >= 0)
        .groupby(["dataset", "site"])
        .agg(points=("point_id", "size"), in_120m_segment=("in_segment", "sum"))
        .to_string()
    )
    print(res[res.dataset == "soil"].groupby(["group", "label"]).size().unstack(fill_value=0).to_string())


# --------------------------------------------------------------------------- pack
def step_pack(cfg: dict, only=None) -> None:
    """Mac-side inputs for Colab (grids, masks, reference tables; imagery is built there) → zip."""
    import zipfile

    out = REPO_ROOT / f"data/colab/{cfg.get('pack_name', 'exp009')}_inputs.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    files = [
        cfg["out"] / "patches.parquet",
        cfg["out"] / "sites.csv",
        cfg["out"] / "fine" / "cells.parquet",
        cfg["out"] / "points.parquet",
    ]
    if cfg["seasons"]["mode"] == "climatology":
        files.append(cfg["out"] / "seasons_blocks.csv")
    for site in selected(cfg, only):
        d = cfg["out"] / site["id"]
        files += [d / "grid.json", d / "zone.npy", d / "high.npy"]
        if cfg["seasons"]["mode"] == "climatology":
            files.append(d / "seasons.json")
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        sys.exit(f"missing inputs: {missing}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(cfg["out"]))
    print(f"→ {out} ({out.stat().st_size / 1e6:.0f} MB). Upload to Google Drive → MyDrive/BRIDGE_colab/")


# --------------------------------------------------------------------------- embed
def model_groups(cfg: dict, spec: str) -> list[str]:
    if spec in cfg["models"]:
        return list(cfg["models"][spec])
    if spec == "all":
        return [m for v in cfg["models"].values() for m in v]
    return spec.split(",")


def fine_models(cfg: dict, spec: str) -> list[str]:
    f = cfg["fine"]["models"]
    if spec in f:
        return list(f[spec])
    if spec == "all":
        return [m for v in f.values() for m in v]
    return spec.split(",")


def pick_device() -> str:
    import os

    import torch

    if os.environ.get("EXP009_DEVICE"):  # e.g. cpu for THOR on a Mac (MPS has no float64)
        return os.environ["EXP009_DEVICE"]

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def tile_margin(cfg: dict, name: str, fine: bool = False) -> int:
    """Outputs dropped at each tile edge (overlapping tiles, see embed_raster / dense_map); from config."""
    olmo = name in cfg["olmoearth"]
    if fine:
        return cfg["fine"]["olmoearth"]["margin"] if olmo else cfg["fine"]["margin_tokens"]
    return cfg["embedding"]["margin_olmoearth"] if olmo else cfg["embedding"]["margin_tokens"]


def is_current(path: Path, margin: int) -> bool:
    """Output exists and was made with this tile margin (files without the key: margin 0, abutting tiles)."""
    if not path.exists():
        return False
    with np.load(path) as z:
        return int(z["margin"]) == margin if "margin" in z.files else margin == 0


def build_embedder(cfg: dict, name: str, dev: str):
    """(embedder, input): "hls", "s2", "hls+s1" or "s2+s1" (Sentinel-1 stacked as extra channels)."""
    from bridge_lc.models.embeddings import EMBED_SPECS, OlmoEarthEmbedder, PatchEmbedder

    if name in cfg["olmoearth"]:
        o = cfg["olmoearth"][name]
        m = OlmoEarthEmbedder(
            name, n_frames=len(cfg["hls"]["seasons"]), dates=olmo_dates(cfg), device=dev, **o
        )
        return m, "s2+s1" if o.get("s1") else "s2"
    m = PatchEmbedder(name, n_frames=len(cfg["hls"]["seasons"]), bands=cfg["hls"]["bands"], device=dev)
    return m, "hls+s1" if EMBED_SPECS[name].get("s1") else "hls"


def read_s1(cfg: dict, path: Path, factor: int, T: int) -> np.ndarray:
    """Sentinel-1 composite (int16 dB × 100, 10 m) → (2, T, H, W) float32 dB on a grid ``factor`` × coarser
    (3 for the 30 m HLS grid: 3 × 3 means of linear power, back to dB); missing → the image fill value."""
    import rasterio

    fill = cfg["imagery"]["fill"]
    with rasterio.open(path) as f:
        a = f.read().astype("float32")
    a[a == fill] = np.nan
    a /= 100.0
    if factor > 1:
        C, H, W = a.shape
        lin = 10 ** (a / 10)
        with np.errstate(all="ignore"):
            lin = np.nanmean(lin.reshape(C, H // factor, factor, W // factor, factor), axis=(2, 4))
            a = 10 * np.log10(lin)
    a = np.where(np.isfinite(a), a, fill).astype("float32")
    C, H, W = a.shape
    return a.reshape(T, C // T, H, W).transpose(1, 0, 2, 3)


def step_embed(cfg: dict, models: list[str], only=None, batch_size=None, amp=None) -> None:
    import pandas as pd
    import rasterio
    import torch

    from bridge_lc.models.embeddings import embed_raster

    em = cfg["embedding"]
    bs = batch_size or em["batch_size"]
    amp = em["amp"] if amp is None else amp
    dev = pick_device()
    if dev == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    T = len(cfg["hls"]["seasons"])
    timing = []
    for name in models:
        mg = tile_margin(cfg, name)
        todo = [s for s in selected(cfg, only) if not is_current(emb_path(cfg, s["id"], name), mg)]
        if not todo:
            print(f"[{name}] embeddings exist for all sites, skipping", flush=True)
            continue
        t0 = time.time()
        model, src = build_embedder(cfg, name, dev)
        print(f"[{name}] loaded in {time.time() - t0:.0f} s on {dev}, layers {model.layers}", flush=True)
        for site in todo:
            t1 = time.time()
            g = load_grid(cfg, site["id"])
            P = cfg["patch_px"]
            gh, gw = g["H"] // P, g["W"] // P
            fill = cfg["imagery"]["fill"]
            if src.startswith("hls"):  # whole site
                tile, patch = em["tile"], P
                pieces = [(hls_path(cfg, site["id"]), 0, 0)]
            else:  # Sentinel-2 at 10 m
                tile = em["tile_olmoearth"]
                patch = P * cfg["hls"]["resolution_m"] // cfg["s2"]["resolution_m"]
                pieces = [(site_in(cfg, site["id"]) / f"s2_{cfg['year']}.tif", 0, 0)]
            pieces = [pc for pc in pieces if pc[0].exists()]
            s1p = site_in(cfg, site["id"]) / f"s1_{cfg['year']}.tif"
            if src.endswith("+s1") and not s1p.exists():
                pieces = []
            if not pieces:
                print(f"[{name}] {site['id']}: no {src} image, skipping", flush=True)
                continue
            if hasattr(model, "set_dates"):  # date-aware encoder: this site's season windows
                model.set_dates(olmo_dates(cfg, site["id"]))
            feats, vfrac, n = {}, np.zeros((gh, gw), "float32"), 0
            for ipath, r0, c0 in pieces:
                with rasterio.open(ipath) as f:
                    x = f.read()
                C = x.shape[0] // T
                H, W = x.shape[1:]
                x = x.reshape(T, C, H, W).transpose(1, 0, 2, 3)  # (C, T, H, W)
                valid = (x != fill).all(axis=(0, 1))  # optical only: radar gaps (layover, shadow) are filled
                parts = [x]  # raw; standardised tile by tile in embed_raster (RAM)
                if src.endswith("+s1"):
                    factor = (
                        cfg["hls"]["resolution_m"] // cfg["s1"]["resolution_m"]
                        if src.startswith("hls")
                        else 1
                    )
                    xs = read_s1(cfg, s1p, factor, T)
                    if xs.shape[2:] != (H, W):
                        sys.exit(f"{s1p.name}: grid {xs.shape[2:]} does not match {ipath.name} {(H, W)}")
                    parts.append(xs)
                fts, vf, nt = embed_raster(
                    model, parts, valid, tile, bs, patch, amp=amp, margin=mg, prep=model.prepare(parts, fill)
                )
                del x, parts
                h, w = H // patch, W // patch
                for ly, v in fts.items():
                    if ly not in feats:
                        feats[ly] = np.zeros((gh, gw, v.shape[-1]), "float16")
                    feats[ly][r0 : r0 + h, c0 : c0 + w] = v[:h, :w]
                vfrac[r0 : r0 + h, c0 : c0 + w] = vf[:h, :w]
                n += nt
            path = emb_path(cfg, site["id"], name)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(tmp, valid_frac=vfrac, margin=mg, **{f"layer{ly}": v for ly, v in feats.items()})
            tmp.rename(path)
            dt = time.time() - t1
            print(
                f"[{name}] {site['id']}: {len(pieces)} image(s), {n} tiles, "
                f"dims {[v.shape[-1] for v in feats.values()]}, {dt:.0f} s",
                flush=True,
            )
            timing.append(
                {"model": name, "site": site["id"], "tiles": n, "seconds": round(dt, 1), "device": dev}
            )
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    if timing:
        tpath = cfg["out"] / "embed_timing.csv"
        old = pd.read_csv(tpath) if tpath.exists() else None
        new = pd.DataFrame(timing)
        (pd.concat([old, new]) if old is not None else new).to_csv(tpath, index=False)


# --------------------------------------------------------------------------- analyze
def spectral_features(cfg: dict, sid: str, rows: np.ndarray, cols: np.ndarray, year=None) -> np.ndarray:
    """Baseline: patch means of the 12 HLS bands (dry + wet) and of NDVI per season."""
    import rasterio

    P, fill = cfg["patch_px"], cfg["imagery"]["fill"]
    with rasterio.open(hls_path(cfg, sid, year)) as f:
        x = f.read().astype("float32")
    x[x == fill] = np.nan
    C, H, W = x.shape
    b = cfg["hls"]["bands"]
    nb = len(b)
    nd = []
    for s in range(C // nb):
        red, nir = x[s * nb + b.index("RED")], x[s * nb + b.index("NIR_NARROW")]
        nd.append((nir - red) / (nir + red + 1e-6))
    x = np.concatenate([x, np.stack(nd)])
    gh, gw = H // P, W // P
    with np.errstate(all="ignore"):
        m = np.nanmean(x[:, : gh * P, : gw * P].reshape(len(x), gh, P, gw, P), axis=(2, 4))
    return m[:, rows, cols].T


def feature_table(cfg: dict, d, year=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{features name: (X for the rows of ``d``, valid mask)}: every embedding found + spectral baseline."""
    out = {}
    names = [m for v in cfg["models"].values() for m in v]
    for name in names:
        print(f"  loading {name}", flush=True)
        per_layer, ok = {}, np.zeros(len(d), bool)
        found = False
        for sid, idx in d.groupby("site").indices.items():
            p = emb_path(cfg, sid, name, year)
            if not p.exists():
                continue
            found = True
            z = np.load(p)
            r, c = d.r.to_numpy()[idx], d.c.to_numpy()[idx]
            ok[idx] = z["valid_frac"][r, c] >= cfg["analysis"]["min_valid_frac"]
            for k in z.files:
                if k.startswith("layer"):
                    a = per_layer.setdefault(k, np.zeros((len(d), z[k].shape[-1]), "float32"))
                    a[idx] = z[k][r, c]
        if found:
            for k, a in per_layer.items():
                out[f"{name}_{k.replace('layer', 'l')}"] = (a, ok)
    X = np.zeros((len(d), 14), "float32")
    for sid, idx in d.groupby("site").indices.items():
        X[idx] = spectral_features(cfg, sid, d.r.to_numpy()[idx], d.c.to_numpy()[idx], year)
    out["spectral"] = (np.nan_to_num(X), np.isfinite(X).all(1))
    if "s1" in cfg:  # radar baseline: patch means of VV, VH (dB) per season, where Sentinel-1 exists
        R = np.full((len(d), 2 * len(cfg["hls"]["seasons"])), np.nan, "float32")
        for sid, idx in d.groupby("site").indices.items():
            p = site_in(cfg, sid) / f"s1_{year or cfg['year']}.tif"
            if p.exists():
                print(f"  radar baseline: {sid}", flush=True)
                R[idx] = radar_features(cfg, p, d.r.to_numpy()[idx], d.c.to_numpy()[idx])
        if np.isfinite(R).any():
            out["radar"] = (np.nan_to_num(R), np.isfinite(R).all(1))
    return out


def radar_features(cfg: dict, path: Path, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Patch means of the Sentinel-1 composite (linear power, back to dB) at 480 m patches → (n, 2·T).

    Read in windows of ``step`` × ``step`` patches, only where requested patches are: a whole 10 m site as
    float32 (plus the copies nanmean makes) is several GB for the long transects and stalled Colab."""
    import rasterio
    from rasterio.windows import Window

    fill = cfg["imagery"]["fill"]
    P = cfg["patch_px"] * cfg["hls"]["resolution_m"] // cfg["s1"]["resolution_m"]
    step = 32  # patches per window side (32 × 48 px at 10 m ≈ 1536 px)
    with rasterio.open(path) as f:
        C, gh, gw = f.count, f.height // P, f.width // P
        out = np.full((len(rows), C), np.nan, "float32")
        wr, wc = rows // step, cols // step
        for br, bc in sorted(set(zip(wr.tolist(), wc.tolist(), strict=True))):
            sel = np.where((wr == br) & (wc == bc))[0]
            r0, c0 = br * step, bc * step
            nr, nc = min(step, gh - r0), min(step, gw - c0)
            a = f.read(window=Window(c0 * P, r0 * P, nc * P, nr * P)).astype("float32")
            a[a == fill] = np.nan
            lin = 10 ** (a / 1000)  # dB × 100 → linear power
            with np.errstate(all="ignore"):
                m = 10 * np.log10(np.nanmean(lin.reshape(C, nr, P, nc, P), axis=(2, 4)))
            out[sel] = m[:, rows[sel] - r0, cols[sel] - c0].T
    return out


def lean_scores(clusters, off, reb, dtype, agree_min: int, class_min: int):
    """Lean of disagreement patches towards the official (+) or the rebuilt (−) class (see config `analysis`).

    Cluster meaning is learned from agreement patches only, as lift = P(class | cluster) / P(class) with +1
    smoothing, so a common class (grassland) does not win by prevalence. A disagreement patch is scored only
    if BOTH its classes have ≥ ``class_min`` agreement patches; otherwise it is counted as unscorable (e.g.
    official savanna where the rebuild almost never maps savanna: the agreement set cannot say what savanna
    looks like). lean = mean(log2 lift_official − log2 lift_rebuilt).
    """
    import pandas as pd

    agree = off == reb
    ct = pd.crosstab(clusters[agree], off[agree])
    n_cls = ct.sum(0)
    ct = ct.loc[:, n_cls >= class_min]
    ok_cl = ct.sum(1) >= agree_min
    prior = ct.sum(0) / ct.values.sum()
    lift = ((ct + 1).div(ct.sum(1) + ct.shape[1], axis=0)).div(prior, axis=1)
    lift = np.log2(lift[ok_cl])
    dis = np.where(~agree)[0]
    s_off = np.full(len(dis), np.nan)
    s_reb = np.full(len(dis), np.nan)
    for k, i in enumerate(dis):
        cl = clusters[i]
        if cl in lift.index and off[i] in lift.columns and reb[i] in lift.columns:
            s_off[k] = lift.at[cl, off[i]]
            s_reb[k] = lift.at[cl, reb[i]]
    t = pd.DataFrame({"type": dtype[dis], "s_off": s_off, "s_reb": s_reb})
    rows = []
    for ty, sub in [("all", t), *t.groupby("type")]:
        s = sub.dropna()
        diff = s.s_off - s.s_reb
        rows.append(
            {
                "type": ty,
                "n_disagree": len(sub),
                "n_scored": len(s),
                "lean": diff.mean(),
                "share_official": (diff > 0).mean(),
                "share_rebuilt": (diff < 0).mean(),
                "log2_lift_off": s.s_off.mean(),
                "log2_lift_reb": s.s_reb.mean(),
            }
        )
    return rows


def loso_accuracy(clusters, ref, sites) -> float:
    """Majority mapping cluster → reference class learned on the other sites, applied to the held-out site."""
    import pandas as pd

    if len(np.unique(sites)) < 2:
        return float("nan")
    correct = 0
    for s in np.unique(sites):
        tr, te = sites != s, sites == s
        ct = pd.crosstab(clusters[tr], ref[tr])
        lut = ct.idxmax(axis=1)
        pred = pd.Series(clusters[te]).map(lut)
        correct += int((pred.to_numpy() == ref[te]).sum())
    return correct / len(ref)


def step_analyze(cfg: dict) -> None:
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_mutual_info_score, homogeneity_completeness_v_measure

    an = cfg["analysis"]
    d = pd.read_parquet(cfg["inputs"] / "patches.parquet")
    d = d[d.in_zone].reset_index(drop=True)
    feats = feature_table(cfg, d)
    common = np.logical_and.reduce([ok for _, ok in feats.values()])
    print(f"{len(feats)} feature sets; {common.sum()} of {len(d)} zone patches valid for all", flush=True)
    d = d[common].reset_index(drop=True)
    refs = {}
    for r in an["references"]:
        v = d[r]
        ok = v.notna() & (v.astype(str) != "-1") & period_mask(cfg, d, r)  # period rule (config `period`)
        refs[r] = v.where(ok).astype(object).to_numpy()
    sites = d.site.to_numpy()
    score_rows, lean_rows = [], []
    clus = {}
    for fname, (X, _) in feats.items():
        X = X[common]
        Z = PCA(min(an["pca_dims"], X.shape[1]), random_state=an["seed"]).fit_transform(
            (X - X.mean(0)) / (X.std(0) + 1e-6)
        )
        for k in an["k"]:
            cl = KMeans(k, n_init=3, random_state=an["seed"]).fit_predict(Z)
            clus[f"{fname}_k{k}"] = cl
            for r, ref in refs.items():
                m = pd.notna(ref)
                h, c, v = homogeneity_completeness_v_measure(ref[m], cl[m])
                score_rows.append(
                    {
                        "features": fname,
                        "k": k,
                        "reference": r,
                        "n": int(m.sum()),
                        "ami": adjusted_mutual_info_score(ref[m], cl[m]),
                        "homogeneity": h,
                        "completeness": c,
                        "v_measure": v,
                        "loso_accuracy": loso_accuracy(cl[m], ref[m], sites[m]),
                    }
                )
            for pair in an["lean_pairs"]:
                a, b = cfg["references"]["disagreement"][pair]
                off, reb = d[a].to_numpy(), d[b].to_numpy()
                ok = (off >= 0) & (reb >= 0)
                for row in lean_scores(
                    cl[ok],
                    off[ok],
                    reb[ok],
                    d[f"dis_{pair}"].to_numpy()[ok],
                    an["min_agree_patches"],
                    an["min_class_agree_patches"],
                ):
                    lean_rows.append({"features": fname, "k": k, "pair": pair, **row})
        print(f"  {fname}: done", flush=True)
    pd.DataFrame(score_rows).to_csv(cfg["out"] / "scores.csv", index=False)
    lean = pd.DataFrame(lean_rows)
    lean["type"] = lean["type"].map(
        lambda t: {0: "same", 1: "grassland_savanna", 2: "forest_nonforest", 3: "other"}.get(t, t)
    )
    lean.to_csv(cfg["out"] / "lean.csv", index=False)
    d[["site", "r", "c"]].assign(**clus).to_parquet(cfg["out"] / "clusters.parquet")
    s = pd.DataFrame(score_rows)
    piv = s[s.k == max(an["k"])].pivot_table(index="features", columns="reference", values="ami").round(3)
    print(f"\nAMI at k = {max(an['k'])} (rows: features, columns: references)\n{piv.to_string()}")
    lv = (
        lean[(lean.k == max(an["k"])) & (lean.type == "all")]
        .pivot_table(index="features", columns="pair", values="lean")
        .round(3)
    )
    print(
        f"\nLean towards the official class on disagreement patches (+ official, − rebuild)\n{lv.to_string()}"
    )


# --------------------------------------------------------------------------- 120 m stage
def high_segments(cfg: dict, elev_grid: np.ndarray) -> list[list[int]]:
    """[r0, r1, c0, c1] in patch units: runs of patch columns holding patches ≥ fine.min_elevation_m."""
    f = cfg["fine"]
    high = np.nan_to_num(elev_grid, nan=-1) >= f["min_elevation_m"]
    gh, gw = high.shape
    cols = np.where(high.any(0))[0]
    if not len(cols):
        return []
    runs, start, prev = [], cols[0], cols[0]
    for c in cols[1:]:
        if c - prev > f["merge_gap_patches"]:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    segs, m = [], f["margin_patches"]
    for a, b in runs:
        rows = np.where(high[:, a : b + 1].any(1))[0]
        segs.append(
            [
                max(0, int(rows[0]) - m),
                min(gh, int(rows[-1]) + 1 + m),
                max(0, int(a) - m),
                min(gw, int(b) + 1 + m),
            ]
        )
    return segs


def add_segments(cfg: dict) -> None:
    """Store the high-Andes segments in each grid.json (run after `sites`)."""
    for site in cfg["sites"]:
        p = cfg["out"] / site["id"] / "grid.json"
        g = json.loads(p.read_text())
        r, c, _, _, lon, lat = patch_centres(cfg, g)
        elev, _ = zone_flags(cfg, lon, lat)
        P = cfg["patch_px"]
        E = np.full((g["H"] // P, g["W"] // P), np.nan, "float32")
        E[r, c] = elev
        g["segments"] = high_segments(cfg, E)
        p.write_text(json.dumps(g, indent=1))
        area = sum((s[1] - s[0]) * (s[3] - s[2]) for s in g["segments"]) * 0.2304
        print(f"  {site['id']}: {len(g['segments'])} high-Andes segment(s), {area:.0f} km²", flush=True)


def fine_dir(cfg: dict, sid: str) -> Path:
    d = cfg["out"] / "fine" / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def fit_pca_from_patches(cfg: dict, name: str, layers) -> dict:
    """PCA per layer, fitted on the 480 m embeddings (same tokens as the sliding window) of the high Andes."""
    from bridge_lc.features.dense import PCA

    path = cfg["out"] / "fine" / f"pca_{name}.npz"
    dims = cfg["fine"]["pca_dims"]
    if path.exists():
        z = np.load(path)
        out = {}
        for ly in layers:
            p = PCA(dims)
            p.mean_, p.components_ = z[f"mean{ly}"], z[f"components{ly}"]
            p.explained_variance_ratio_ = z[f"evr{ly}"]
            out[ly] = p
        return out
    samples = {ly: [] for ly in layers}
    for site in cfg["sites"]:
        e = emb_path(cfg, site["id"], name)
        if not e.exists():  # PCA should see every site: run `embed` for all sites before `dense`
            print(
                f"[{name}] WARNING: no 480 m embeddings for {site['id']}, PCA fitted without it", flush=True
            )
            continue
        z = np.load(e)
        g = load_grid(cfg, site["id"])
        keep = np.zeros(z["valid_frac"].shape, bool)
        for r0, r1, c0, c1 in g.get("segments", []):
            keep[r0:r1, c0:c1] = True
        keep &= z["valid_frac"] >= cfg["fine"]["min_valid_frac"]
        for ly in layers:
            samples[ly].append(z[f"layer{ly}"][keep].astype("float32"))
    pcas = {ly: PCA(dims).fit(np.concatenate(v)) for ly, v in samples.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        **{f"mean{ly}": p.mean_ for ly, p in pcas.items()},
        **{f"components{ly}": p.components_ for ly, p in pcas.items()},
        **{f"evr{ly}": p.explained_variance_ratio_ for ly, p in pcas.items()},
    )
    print(
        f"[{name}] PCA-{dims} from {sum(len(v[0]) for v in [samples[layers[0]]])} patches, variance kept "
        f"{ {ly: round(float(p.explained_variance_ratio_.sum()), 3) for ly, p in pcas.items()} }",
        flush=True,
    )
    return pcas


def read_window(path: Path, r0: int, r1: int, c0: int, c1: int):
    import rasterio

    with rasterio.open(path) as f:
        return f.read(window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0))


def step_dense(cfg: dict, models: list[str], only=None, batch_size=None, amp=None) -> None:
    """120 m features on the high-Andes segments → fine/<site>/dense_<model>_s<k>.npz (PCA-projected)."""
    import pandas as pd
    import torch

    from bridge_lc.features.dense import PCA, dense_map, window_valid_frac
    from bridge_lc.models.embeddings import OlmoEarthEmbedder, PatchEmbedder, embed_raster

    f, em = cfg["fine"], cfg["embedding"]
    bs = batch_size or em["batch_size"]
    amp = bool(em["amp"] if amp is None else amp)
    dev = pick_device()
    amp = amp and dev == "cuda"
    T, P, stride = len(cfg["hls"]["seasons"]), cfg["patch_px"], f["stride"]
    timing = []
    for name in models:
        sites = [s for s in selected(cfg, only) if load_grid(cfg, s["id"]).get("segments")]
        todo = [
            (s, k)
            for s in sites
            for k in range(len(load_grid(cfg, s["id"])["segments"]))
            if not is_current(dense_path(cfg, s["id"], name, k), tile_margin(cfg, name, True))
        ]
        if not todo:
            print(f"[{name}] dense features exist, skipping", flush=True)
            continue
        t0 = time.time()
        olmo = name in cfg["olmoearth"]
        if olmo:
            o = cfg["olmoearth"][name] | {
                "patch_size": f["olmoearth"]["patch_size"],
                "out_patch": f["olmoearth"]["out_patch"],
            }
            model = OlmoEarthEmbedder(name, n_frames=T, dates=olmo_dates(cfg), device=dev, **o)
            pcas, ppath = None, cfg["out"] / "fine" / f"pca_{name}_m{tile_margin(cfg, name, True)}.npz"
        else:
            model = PatchEmbedder(name, n_frames=T, bands=cfg["hls"]["bands"], device=dev)
            pcas = fit_pca_from_patches(cfg, name, model.layers)
        print(f"[{name}] loaded in {time.time() - t0:.0f} s on {dev}, stride {stride} px", flush=True)

        def embed(xb, model=model):
            outs = model(torch.from_numpy(xb).to(dev), amp=amp)
            return {ly: v.float().cpu().numpy() for ly, v in outs.items()}

        for site, k in todo:
            g = load_grid(cfg, site["id"])
            r0, r1, c0, c1 = g["segments"][k]
            t1 = time.time()
            if olmo:
                q = P * cfg["hls"]["resolution_m"] // cfg["s2"]["resolution_m"]  # 48 px per patch at 10 m
                ipath = site_in(cfg, site["id"]) / f"s2_{cfg['year']}.tif"
                if not ipath.exists():
                    print(f"[{name}] {site['id']} s{k}: no Sentinel-2 image, skipping", flush=True)
                    continue
                x = read_window(ipath, r0 * q, r1 * q, c0 * q, c1 * q)
                fill = cfg["imagery"]["fill"]
            else:
                x = read_window(hls_path(cfg, site["id"]), r0 * P, r1 * P, c0 * P, c1 * P)
                fill = cfg["imagery"]["fill"]
            C = x.shape[0] // T
            H, W = x.shape[1:]
            x = x.reshape(T, C, H, W).transpose(1, 0, 2, 3)
            valid = (x != fill).all(axis=(0, 1))
            x = model.standardise(x, fill)
            if olmo:
                feats, _, _ = embed_raster(
                    model,
                    x,
                    valid,
                    f["olmoearth"]["tile"],
                    bs,
                    f["olmoearth"]["out_patch"],
                    margin=tile_margin(cfg, name, True),
                )
                Hc, Wc = (r1 - r0) * P // stride, (c1 - c0) * P // stride
                feats = {ly: v[:Hc, :Wc].astype("float32") for ly, v in feats.items()}
                op = f["olmoearth"]["out_patch"]
                vf = valid[: Hc * op, : Wc * op].reshape(Hc, op, Wc, op).mean(axis=(1, 3))
                if pcas is None:  # OlmoEarth: PCA fitted on its own cells (first segment seen)
                    if ppath.exists():
                        z = np.load(ppath)
                        p = PCA(f["pca_dims"])
                        p.mean_, p.components_ = z["meanlast"], z["componentslast"]
                        p.explained_variance_ratio_ = z["evrlast"]
                    else:
                        a = feats["last"][vf >= f["min_valid_frac"]]
                        rng = np.random.default_rng(0)
                        p = PCA(f["pca_dims"]).fit(a[rng.permutation(len(a))[:200_000]])
                        np.savez(
                            ppath,
                            meanlast=p.mean_,
                            componentslast=p.components_,
                            evrlast=p.explained_variance_ratio_,
                        )
                    pcas = {"last": p}
                feats = {
                    ly: pcas[ly].transform(v.reshape(-1, v.shape[-1])).reshape(Hc, Wc, -1)
                    for ly, v in feats.items()
                }
            else:
                feats = dense_map(
                    embed,
                    x,
                    stride=stride,
                    tile=em["tile"],
                    P=P,
                    batch_size=bs,
                    margin=tile_margin(cfg, name, True),
                    project=lambda ly, a, pcas=pcas: (
                        pcas[ly].transform(a.reshape(-1, a.shape[-1])).reshape(*a.shape[:-1], -1)
                    ),
                )
                vf = window_valid_frac(valid, stride, P)
            del x
            fine_dir(cfg, site["id"])
            path = dense_path(cfg, site["id"], name, k)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(
                tmp,
                segment=np.array([r0, r1, c0, c1]),
                stride=stride,
                margin=tile_margin(cfg, name, True),
                valid_frac=vf.astype("float16"),
                **{f"layer{ly}": v.astype("float16") for ly, v in feats.items()},
            )
            tmp.rename(path)
            dt = time.time() - t1
            km2 = (r1 - r0) * (c1 - c0) * 0.2304
            print(f"[{name}] {site['id']} s{k}: {km2:.0f} km², {dt:.0f} s", flush=True)
            timing.append(
                {
                    "model": name,
                    "site": site["id"],
                    "segment": k,
                    "km2": round(km2),
                    "seconds": round(dt, 1),
                    "device": dev,
                }
            )
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    if timing:
        tpath = cfg["out"] / "dense_timing.csv"
        new = pd.DataFrame(timing)
        (pd.concat([pd.read_csv(tpath), new]) if tpath.exists() else new).to_csv(tpath, index=False)


def cell_centres(cfg: dict, g: dict, seg):
    """120 m cells of a segment: rows / cols within the segment, centre x / y and lon / lat."""
    from pyproj import Transformer

    r0, r1, c0, c1 = seg
    s = cfg["fine"]["stride"]
    k = cfg["patch_px"] // s
    i, j = np.meshgrid(np.arange((r1 - r0) * k), np.arange((c1 - c0) * k), indexing="ij")
    i, j = i.ravel(), j.ravel()
    res = g["res"] * s
    x = g["x0"] + c0 * cfg["patch_px"] * g["res"] + (j + 0.5) * res
    y = g["y1"] - r0 * cfg["patch_px"] * g["res"] - (i + 0.5) * res
    lon, lat = Transformer.from_crs(g["crs"], 4326, always_xy=True).transform(x, y)
    return i, j, x, y, np.asarray(lon), np.asarray(lat)


def worldcover_cells(cfg: dict, g: dict, seg) -> dict[str, np.ndarray]:
    """WorldCover 2020 class fractions (%) on the 120 m cells of a segment (from the cached 10 m site map)."""
    wc = cfg["references"]["worldcover"]
    r0, r1, c0, c1 = seg
    q = cfg["patch_px"] * g["res"] // wc["resolution_m"]  # 10 m pixels per patch
    a = worldcover_site(cfg, g)[r0 * q : r1 * q, c0 * q : c1 * q]
    block = cfg["fine"]["stride"] * g["res"] // wc["resolution_m"]
    fr = class_fractions(a, int(block), cfg["fine"]["worldcover_classes"])
    return {f"wc_{n}": fr[int(c)] for c, n in cfg["fine"]["worldcover_classes"].items()}


def step_fine_refs(cfg: dict, only=None) -> None:
    """References at every 120 m cell of the high-Andes segments → fine/cells.parquet."""
    import geopandas as gpd
    import pandas as pd

    rf = cfg["references"]
    parts = []
    for site in selected(cfg, only):
        g = load_grid(cfg, site["id"])
        for k, seg in enumerate(g.get("segments", [])):
            path = fine_dir(cfg, site["id"]) / f"cells_s{k}.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path))
                continue
            i, j, x, y, lon, lat = cell_centres(cfg, g, seg)
            elev, _ = zone_flags(cfg, lon, lat)
            d = pd.DataFrame(
                {
                    "site": site["id"],
                    "segment": k,
                    "i": i,
                    "j": j,
                    "x": x,
                    "y": y,
                    "lon": lon,
                    "lat": lat,
                    "elev": elev,
                }
            )
            for name, tmpl in rf["modis"].items():
                d[name] = sample_raster(REPO_ROOT / tmpl.format(year=cfg["year"]), lon, lat)
            for name, a in worldcover_cells(cfg, g, seg).items():
                d[name] = a[i, j]
            d = d[np.nan_to_num(d.elev, nan=-1) >= cfg["fine"]["cell_min_elevation_m"]]
            d.to_parquet(path)
            print(f"[{site['id']}] s{k}: {len(d)} cells with MODIS + WorldCover", flush=True)
            parts.append(d)
    allc = pd.concat(parts, ignore_index=True)
    pts = gpd.GeoDataFrame(allc[["site"]], geometry=gpd.points_from_xy(allc.lon, allc.lat), crs=4326)
    allc = allc.join(national_groups(cfg, pts, tag="cells"))
    allc.to_parquet(cfg["out"] / "fine" / "cells.parquet")
    print(f"→ fine/cells.parquet: {len(allc)} cells ≥ {cfg['fine']['cell_min_elevation_m']} m")


def fine_features(cfg: dict, c, year=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{features: (X, valid)} for the rows of the cell table ``c``: every dense file found + spectral."""
    names = [m for v in cfg["fine"]["models"].values() for m in v]
    out = {}
    groups = c.groupby(["site", "segment"]).indices
    for name in names:
        per, ok, found = {}, np.zeros(len(c), bool), False
        for (sid, k), idx in groups.items():
            p = dense_path(cfg, sid, name, k, year)
            if not p.exists():
                continue
            found = True
            z = np.load(p)
            i, j = c.i.to_numpy()[idx], c.j.to_numpy()[idx]
            ok[idx] = z["valid_frac"][i, j] >= cfg["fine"]["min_valid_frac"]
            for key in z.files:
                if key.startswith("layer"):
                    a = per.setdefault(key, np.zeros((len(c), z[key].shape[-1]), "float32"))
                    a[idx] = z[key][i, j]
        if found:
            out.update({f"{name}_{key.replace('layer', 'l')}": (a, ok) for key, a in per.items()})
    # baseline: 120 m cell means of the 12 HLS bands + NDVI per season (what plain pixels show at this scale)
    X = np.full((len(c), 14), np.nan, "float32")
    s, P, fill = cfg["fine"]["stride"], cfg["patch_px"], cfg["imagery"]["fill"]
    b = cfg["hls"]["bands"]
    for (sid, k), idx in groups.items():
        g = load_grid(cfg, sid)
        r0, r1, c0, c1 = g["segments"][k]
        x = read_window(hls_path(cfg, sid, year), r0 * P, r1 * P, c0 * P, c1 * P)
        x = x.astype("float32")
        x[x == fill] = np.nan
        nb = len(b)
        nd = [
            (x[t * nb + b.index("NIR_NARROW")] - x[t * nb + b.index("RED")])
            / (x[t * nb + b.index("NIR_NARROW")] + x[t * nb + b.index("RED")] + 1e-6)
            for t in range(2)
        ]
        x = np.concatenate([x, np.stack(nd)])
        C, H, W = x.shape
        with np.errstate(all="ignore"):
            m = np.nanmean(x.reshape(C, H // s, s, W // s, s), axis=(2, 4))
        X[idx] = m[:, c.i.to_numpy()[idx], c.j.to_numpy()[idx]].T
    out["spectral"] = (np.nan_to_num(X), np.isfinite(X).all(1))
    return out


def cluster_profiles(c, labels: np.ndarray, maps: np.ndarray, cfg: dict):
    """One row per fine cluster: size, elevation, NDVI, top references, wetland enrichment, tree groups."""
    import pandas as pd

    at = cfg["atlas"]
    km2 = (cfg["fine"]["stride"] * cfg["hls"]["resolution_m"]) ** 2 / 1e6
    wet = {}
    for r in at["wetland_refs"]:
        if r in c:
            v = c[r]
            wet[r] = (
                (v.fillna(0).astype(float) >= 50).to_numpy()
                if r.startswith("wc_")
                else v.fillna(False).astype(bool).to_numpy()
            )
    base = {r: v.mean() for r, v in wet.items()}

    def top(series, n=3):
        vc = series.dropna().astype(str).value_counts(normalize=True).head(n)
        return "; ".join(f"{k} {v:.0%}" for k, v in vc.items())

    rows = []
    for cl in range(labels.max() + 1):
        m = labels == cl
        s = c[m]
        row = {
            "cluster": cl,
            "cells": int(m.sum()),
            "km2": round(m.sum() * km2, 1),
            "sites": top(s.site, 4),
            "elev_p10": s.elev.quantile(0.1),
            "elev_p50": s.elev.median(),
            "elev_p90": s.elev.quantile(0.9),
            "ndvi_dry": s.ndvi_dry.mean(),
            "ndvi_wet": s.ndvi_wet.mean(),
            "grp_nat": top(s.grp_nat),
            "eco_label": top(s.eco_label),
            "igbp_official": top(s.igbp_official, 2),
            "high_andean_share": s.grp_nat.isin(at["high_andean_groups"]).mean(),
        }
        for r, v in wet.items():
            row[f"{r}_share"] = v[m].mean()
            row[f"{r}_enrich"] = v[m].mean() / base[r] if base[r] > 0 else np.nan
        for n in cfg["fine"]["worldcover_classes"].values():
            if f"wc_{n}" in s:
                row[f"wc_{n}"] = s[f"wc_{n}"].where(s[f"wc_{n}"] >= 0).mean()
        for L in at["levels"]:
            row[f"group_L{L}"] = int(maps[L][cl])
        rows.append(row)
    return pd.DataFrame(rows)


def step_atlas(cfg: dict) -> None:
    import pandas as pd
    import rasterio
    from rasterio.transform import Affine

    from bridge_lc.evaluation.hierarchy import kmeans, ward_levels

    at = cfg["atlas"]
    c = pd.read_parquet(cfg["inputs"] / "fine" / "cells.parquet")
    feats = fine_features(cfg, c)
    common = np.logical_and.reduce([ok for _, ok in feats.values()])
    print(f"{len(feats)} feature sets, {common.sum()} of {len(c)} cells valid for all", flush=True)
    sp = feats["spectral"][0]
    c = c.assign(ndvi_dry=sp[:, 12], ndvi_wet=sp[:, 13])[common].reset_index(drop=True)
    odir = cfg["out"] / "atlas"
    odir.mkdir(parents=True, exist_ok=True)
    c[["site", "segment", "i", "j"]].to_parquet(odir / "cells_index.parquet")  # rows of labels_*.npy
    dev = pick_device() if importlib.util.find_spec("torch") else "cpu"
    dev = "cpu" if dev == "mps" else dev
    summary = []
    for fname, (X, _) in feats.items():
        X = X[common]
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        labels, centers, _ = kmeans(X, at["k_fine"], at["n_init"], at["iters"], at["seed"], dev)
        maps = ward_levels(centers, np.bincount(labels, minlength=at["k_fine"]))
        prof = cluster_profiles(c, labels, maps, cfg)
        prof.to_csv(odir / f"profiles_{fname}.csv", index=False)
        np.save(odir / f"labels_{fname}.npy", labels.astype("int16"))
        # sub-structure of páramo / puna / wetland cells: how many fine clusters hold 90 % of them
        hi = c.grp_nat.isin(at["high_andean_groups"]).to_numpy()
        share = np.sort(np.bincount(labels[hi], minlength=at["k_fine"]))[::-1] / max(hi.sum(), 1)
        n90 = int(np.searchsorted(np.cumsum(share), 0.9) + 1)
        row = {"features": fname, "cells": len(labels), "clusters_holding_90pct_high_andean": n90}
        for r in at["wetland_refs"]:
            col = f"{r}_enrich"
            if col in prof:
                big = prof[prof.cells >= 50]
                row[f"max_{col}"] = big[col].max()
                row[f"n_clusters_{r}_enrich_ge3"] = int((big[col] >= 3).sum())
        summary.append(row)
        # cluster maps per segment (GeoTIFF, 0 … k−1, 255 = no data) for QGIS
        for (sid, k), idx in c.groupby(["site", "segment"]).indices.items():
            g = load_grid(cfg, sid)
            r0, r1, c0, c1 = g["segments"][k]
            s = cfg["fine"]["stride"]
            q = cfg["patch_px"] // s
            grid = np.full(((r1 - r0) * q, (c1 - c0) * q), 255, "uint8")
            grid[c.i.to_numpy()[idx], c.j.to_numpy()[idx]] = labels[idx]
            res = g["res"] * s
            tr = Affine(
                res,
                0,
                g["x0"] + c0 * cfg["patch_px"] * g["res"],
                0,
                -res,
                g["y1"] - r0 * cfg["patch_px"] * g["res"],
            )
            with rasterio.open(
                odir / f"clusters_{fname}_{sid}_s{k}.tif",
                "w",
                driver="GTiff",
                height=grid.shape[0],
                width=grid.shape[1],
                count=1,
                dtype="uint8",
                crs=g["crs"],
                transform=tr,
                nodata=255,
                compress="deflate",
            ) as dst:
                dst.write(grid, 1)
        print(f"  {fname}: {n90} fine clusters hold 90 % of páramo / puna / wetland cells", flush=True)
    s = pd.DataFrame(summary)
    s.to_csv(odir / "summary.csv", index=False)
    print(s.round(2).to_string(index=False))


# --------------------------------------------------------------------------- deeper frozen analysis
def last_layers(feats: dict) -> dict:
    """One feature set per encoder: its deepest layer (names '<model>_l<n>' or '<model>_llast')."""
    best: dict[str, tuple[float, str]] = {}
    for k in feats:
        if k == "spectral" or "_l" not in k:
            continue
        model, ly = k.rsplit("_l", 1)
        rank = float("inf") if ly == "last" else float(ly)
        if model not in best or rank > best[model][0]:
            best[model] = (rank, k)
    return {m: feats[k] for m, (_, k) in best.items()}


def with_baselines(cfg: dict, d, feats: dict) -> dict:
    """Encoders (deepest layer) + the `deep.baselines`: elevation, spectral, spectral + elevation."""
    out = last_layers(feats)
    for name, spec in cfg["deep"]["baselines"].items():
        cols, ok = [], np.ones(len(d), bool)
        parts = [spec] if isinstance(spec, str) else spec
        if any(s in ("spectral", "radar") and s not in feats for s in parts):
            print(
                f"  baseline {name}: {[s for s in parts if s not in feats and s not in d]} missing, skipped"
            )
            continue
        for s in parts:
            if s in ("spectral", "radar"):
                X, v = feats[s]
                cols.append(X)
                ok &= v
            else:
                v = d[s].to_numpy(float)[:, None]
                cols.append(np.nan_to_num(v))
                ok &= np.isfinite(v[:, 0])
        out[f"baseline_{name}"] = (np.concatenate(cols, 1).astype("float32"), ok)
    return out


def subclass_profile(c, lab: np.ndarray, soil=None) -> list[dict]:
    """Sub-clusters of one class: size, elevation, NDVI, WorldCover, wetland references, soil points."""
    rows = []
    for s in np.unique(lab):
        m = lab == s
        t = c[m]

        def top(col, n=2, t=t):
            vc = t[col].dropna().astype(str).value_counts(normalize=True).head(n)
            return "; ".join(f"{k} {v:.0%}" for k, v in vc.items())

        row = {
            "sub": int(s),
            "cells": int(m.sum()),
            "share": m.mean(),
            "elev_p50": t.elev.median(),
            "ndvi_dry": t.ndvi_dry.mean(),
            "ndvi_wet": t.ndvi_wet.mean(),
            "sites": top("site", 3),
            "eco_label": top("eco_label", 2),
            "col_paramo25k": top("col_paramo25k_label", 2),
            "bofedal_inv": t.bofedal_inv.fillna(False).astype(bool).mean(),
            "wet_flag": t.wet_flag.fillna(False).astype(bool).mean(),
        }
        for w in ("grass", "shrub", "tree", "herb_wetland", "bare", "water", "snow", "crop"):
            if f"wc_{w}" in t:
                row[f"wc_{w}"] = t[f"wc_{w}"].where(t[f"wc_{w}"] >= 0).mean()
        if soil is not None:
            ss = soil[soil["sub_id"] == s]
            row["soil_points"] = "; ".join(f"{k} {v}" for k, v in ss.label.value_counts().items())
        rows.append(row)
    return rows


def soil_tests(cfg: dict, soil, sets: dict, scale: str) -> tuple[list, list]:
    """Soil survey points: cover class (linear probe and k-NN) and hydrophysical properties (ridge), one
    catchment held out at a time. ``sets`` = {features: (X, valid)} for the rows of ``soil``."""
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    from bridge_lc.evaluation.probes import probe_cv

    dp = cfg["deep"]
    ok = np.logical_and.reduce([v for _, v in sets.values()])
    soil = soil[ok].reset_index(drop=True)
    grp = soil.group.to_numpy()
    fold = np.unique(grp, return_inverse=True)[1]
    unit = ["site", "r", "c"] if scale == "480m" else ["site", "segment", "i", "j"]
    n_units = soil[unit].drop_duplicates().shape[0]
    print(f"[deep] soil points {scale}: {len(soil)} points in {n_units} units, catchments {sorted(set(grp))}")
    rows, props = [], []
    for fname, (X, _) in sets.items():
        X = X[ok]
        r = probe_cv(
            X,
            soil.label.to_numpy(),
            fold,
            min_class_n=5,
            max_train=None,
            pca_dims=16,
            C=dp["soil"]["C"],
            seed=dp["seed"],
        )
        base = {"features": fname, "scale": scale, "validation": "catchment held out"}
        rows.append({**base, "points": "soil_cover", **{k: v for k, v in r.items() if k != "pred"}})
        pk = np.full(len(soil), "", dtype=object)
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            sc = StandardScaler().fit(X[tr])
            knn = KNeighborsClassifier(dp["soil"]["knn"]).fit(sc.transform(X[tr]), soil.label[tr])
            pk[te] = knn.predict(sc.transform(X[te]))
        rows.append(
            {
                **base,
                "points": "soil_cover_knn",
                "n": len(soil),
                "n_classes": soil.label.nunique(),
                "balanced_accuracy": balanced_accuracy_score(soil.label, pk.astype(str)),
                "accuracy": float((pk == soil.label.to_numpy()).mean()),
            }
        )
        for prop in cfg["points"]["soil"]["properties"]:
            y = soil[prop].to_numpy(float)
            if prop in cfg["points"]["soil"]["log_properties"]:
                y = np.log10(np.clip(y, 1e-3, None))
            m = np.isfinite(y)
            yp = np.full(len(y), np.nan)
            for k in np.unique(fold):
                tr, te = m & (fold != k), m & (fold == k)
                if tr.sum() < 10 or te.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[tr])
                p = PCA(min(10, X.shape[1], tr.sum() - 1)).fit(sc.transform(X[tr]))
                reg = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(p.transform(sc.transform(X[tr])), y[tr])
                yp[te] = reg.predict(p.transform(sc.transform(X[te])))
            v = m & np.isfinite(yp)
            ss_res, ss_tot = ((y[v] - yp[v]) ** 2).sum(), ((y[v] - y[v].mean()) ** 2).sum()
            props.append(
                {
                    "features": fname,
                    "scale": scale,
                    "property": prop,
                    "n": int(v.sum()),
                    "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
                    "spearman": spearmanr(y[v], yp[v]).statistic if v.sum() > 2 else np.nan,
                }
            )
    return rows, props


def subclasses(cfg: dict, t, enc: dict, key: list[str], soil, scale: str, min_n: int):
    """k-means inside each high-Andean class (k by silhouette), profiles, and agreement (ARI) between feature
    sets on the same units. ``t``: units (patches or cells) of the high-Andean groups; ``enc``: {name: X}."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    dp, sc = cfg["deep"], cfg["deep"]["subclass"]
    ukey = t[key].astype(str).agg("|".join, axis=1).to_numpy()
    skey = soil[key].astype(str).agg("|".join, axis=1) if soil is not None and len(soil) else None
    print(f"[deep] sub-classes {scale}: {len(t)} high-Andean units, {len(enc)} feature sets", flush=True)
    rows, agree, labels = [], [], {}
    rng = np.random.default_rng(dp["seed"])
    for by in sc["by"]:
        strata = t[by].astype(object).where(period_mask(cfg, t, by))  # period rule on the stratifier
        vc = strata.value_counts()
        for cls in vc[vc >= min_n].index:
            idx = np.flatnonzero((strata == cls).to_numpy())
            labs = {}
            for fname, X in enc.items():
                Z = X[idx]
                Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
                Z = PCA(min(16, Z.shape[1]), random_state=dp["seed"]).fit_transform(Z)
                fi = (
                    np.arange(len(idx))
                    if len(idx) <= sc["sample"]
                    else rng.choice(len(idx), sc["sample"], False)
                )
                si = fi[: sc["silhouette_sample"]]
                best = None
                for k in sc["k"]:
                    km = KMeans(k, n_init=3, random_state=dp["seed"]).fit(Z[fi])
                    s = silhouette_score(Z[si], km.predict(Z[si]))
                    if best is None or s > best[0]:
                        best = (s, k, km)
                lab = best[2].predict(Z)
                labs[fname] = lab
                soil_in = None
                if skey is not None:
                    where = dict(zip(ukey[idx], lab, strict=True))
                    soil_in = soil[skey.isin(where).to_numpy()].assign(
                        sub_id=skey[skey.isin(where)].map(where)
                    )
                for row in subclass_profile(t.iloc[idx], lab, soil_in):
                    rows.append(
                        {
                            "scale": scale,
                            "by": by,
                            "class": cls,
                            "features": fname,
                            "k": best[1],
                            "silhouette": best[0],
                            **row,
                        }
                    )
                labels[f"{by}|{cls}|{fname}"] = (idx, lab)
            names = list(labs)
            for i1, n1 in enumerate(names):
                for n2 in names[i1 + 1 :]:
                    agree.append(
                        {
                            "scale": scale,
                            "by": by,
                            "class": cls,
                            "a": n1,
                            "b": n2,
                            "ari": adjusted_rand_score(labs[n1], labs[n2]),
                        }
                    )
            print(f"  {scale} {by} = {cls}: {len(idx)} units", flush=True)
    return rows, agree, labels


def save_subclass_labels(t, key: list[str], labels: dict, path: Path) -> None:
    """Sub-class per unit: one column '<by>|<class>|<features>' per class and feature set (−1 = outside)."""
    out = t[key].copy()
    for name, (idx, lab) in labels.items():
        col = np.full(len(t), -1, "int16")
        col[idx] = lab
        out[name] = col
    out.to_parquet(path)


def step_deep(cfg: dict, only=None) -> None:
    """Deeper frozen analysis → deep/: probes, probe adjudication, boundaries, points, 120 m sub-classes."""
    import pandas as pd

    from bridge_lc.evaluation.probes import (
        adjudicate,
        boundary_auc,
        neighbour_pairs,
        probe_cv,
        site_block_folds,
    )

    dp = cfg["deep"]
    odir = cfg["out"] / "deep"
    odir.mkdir(parents=True, exist_ok=True)
    pkw = dict(min_class_n=dp["min_class_n"], max_train=dp["max_train"], pca_dims=dp["pca_dims"], C=dp["C"])

    # ---- 480 m: zone patches valid for every feature set
    d = pd.read_parquet(cfg["inputs"] / "patches.parquet")
    d = d[d.in_zone & (d.site.isin(only) if only else True)].reset_index(drop=True)
    sets = with_baselines(cfg, d, feature_table(cfg, d))
    common = np.logical_and.reduce([ok for _, ok in sets.values()])
    d = d[common].reset_index(drop=True)
    sets = {k: X[common] for k, (X, _) in sets.items()}
    print(f"[deep] 480 m: {len(sets)} feature sets, {len(d)} patches valid for all", flush=True)
    folds = site_block_folds(d.site, d.x, d.y, dp["block_m"], dp["n_folds"], dp["seed"])
    per_ok = {
        t: period_mask(cfg, d, t) for t in set(dp["probe_targets"]) | set(dp["boundary_refs"]) if t in d
    }
    for t, m in sorted(per_ok.items()):
        out = int((d[t].notna() & ~m).sum())
        if out:
            print(f"  period rule: {t}: {out} of {int(d[t].notna().sum())} labelled patches out of period")
    rows, adj_rows, bnd_rows = [], [], []
    a_idx, b_idx = neighbour_pairs(d.r, d.c, d.site)
    for fname, X in sets.items():
        t0 = time.time()
        for target in dp["probe_targets"]:
            if target not in d:
                continue
            y = d[target].astype(object).where(per_ok[target]).to_numpy()
            r = probe_cv(X, y, folds, seed=dp["seed"], **pkw)
            rows.append(
                {
                    "features": fname,
                    "target": target,
                    "n_out_of_period": int((d[target].notna() & ~per_ok[target]).sum()),
                    **{k: v for k, v in r.items() if k != "pred"},
                }
            )
        for pair in dp["adjudicate_pairs"]:
            o, b = cfg["references"]["disagreement"][pair]
            r = adjudicate(
                X,
                d[o].to_numpy(),
                d[b].to_numpy(),
                folds,
                min_class_n=dp["min_adjudicate_class_n"],
                max_train=dp["max_train"],
                pca_dims=dp["pca_dims"],
                C=dp["C"],
                seed=dp["seed"],
            )
            dtype = (
                d[f"dis_{pair}"].map({1: "grassland_savanna", 2: "forest_nonforest", 3: "other"}).to_numpy()
            )
            off, reb = d[o].astype(str).to_numpy(), d[b].astype(str).to_numpy()
            dis = (d[o] >= 0).to_numpy() & (d[b] >= 0).to_numpy() & (off != reb)
            for ty in ["all", "grassland_savanna", "forest_nonforest", "other"]:
                m = dis if ty == "all" else dis & (dtype == ty)
                s = m & r["scored"]
                n = int(s.sum())
                adj_rows.append(
                    {
                        "features": fname,
                        "pair": pair,
                        "type": ty,
                        "n_disagree": int(m.sum()),
                        "n_scored": n,
                        "official": (r["pred"][s] == off[s]).mean() if n else np.nan,
                        "rebuilt": (r["pred"][s] == reb[s]).mean() if n else np.nan,
                    }
                )
        for ref in dp["boundary_refs"]:
            lab = d[ref].astype(object).where(per_ok[ref]).to_numpy()
            bnd_rows.append({"features": fname, "reference": ref, **boundary_auc(X, lab, a_idx, b_idx)})
        print(f"  {fname}: probes, adjudication, boundaries ({time.time() - t0:.0f} s)", flush=True)
    probes = pd.DataFrame(rows)
    probes.to_csv(odir / "probes_480m.csv", index=False)
    adj = pd.DataFrame(adj_rows).assign(neither=lambda t: 1 - t.official - t.rebuilt)
    adj.to_csv(odir / "adjudication.csv", index=False)
    pd.DataFrame(bnd_rows).to_csv(odir / "boundaries.csv", index=False)

    # ---- points: GLanCE (480 m patches, spatial blocks) and soil survey (120 m cells, catchment held out)
    pts = pd.read_parquet(cfg["inputs"] / "points.parquet")
    pts = pts[pts.site.isin(only)] if only else pts
    prow = []
    from bridge_lc.evaluation.period import interval_contains

    gl = pts[(pts.dataset == "glance") & pts.in_zone]
    gl = gl[interval_contains(gl.year_start, gl.year_end, cfg["base_year"])].reset_index(drop=True)
    if len(gl):
        gs = with_baselines(cfg, gl, feature_table(cfg, gl))
        ok = np.logical_and.reduce([v for _, v in gs.values()])
        gl = gl[ok].reset_index(drop=True)
        gf = site_block_folds(gl.site, gl.x, gl.y, dp["block_m"], dp["n_folds"], dp["seed"])
        for fname, (X, _) in gs.items():
            r = probe_cv(X[ok], gl.label.to_numpy(), gf, seed=dp["seed"], **pkw)
            prow.append(
                {
                    "features": fname,
                    "points": "glance_l1",
                    "scale": "480m",
                    "validation": "10 km blocks",
                    **{k: v for k, v in r.items() if k != "pred"},
                }
            )
    # soil survey at both native scales: 480 m patches (every encoder), 120 m cells (OlmoEarth)
    soil_all = pts[pts.dataset == "soil"].reset_index(drop=True)
    sprop_rows = []
    sub_rows, agree_rows = [], []
    syear = cfg["points"]["soil"]["year"]
    fyear = None if abs(syear - cfg["base_year"]) <= cfg["period"]["max_gap_years"]["field"] else syear
    names = [m for v in cfg["models"].values() for m in v]
    have = len(soil_all) and any(
        emb_path(cfg, sid, m, fyear).exists() for sid in soil_all.site.unique() for m in names
    )
    if len(soil_all) and not have:
        print(
            f"[deep] soil survey {syear}: out of the {cfg['base_year']} period and no {syear} embeddings;"
            f" build them with --year {syear} --sites {','.join(soil_all.site.unique())} (notebook)"
        )
    elif len(soil_all):
        if fyear:
            print(f"[deep] soil survey {syear}: compared with {syear} imagery (period rule)", flush=True)
        s480 = soil_all[soil_all.r >= 0].reset_index(drop=True)
        f480 = feature_table(cfg, s480, year=fyear)
        r1, r2 = soil_tests(cfg, s480, with_baselines(cfg, s480, f480), f"480m_{syear if fyear else 'base'}")
        prow += r1
        sprop_rows += r2
        s120 = soil_all[soil_all.segment >= 0].reset_index(drop=True)
        f120 = fine_features(cfg, s120, year=fyear)
        if len(last_layers(f120)):
            r1, r2 = soil_tests(
                cfg, s120, with_baselines(cfg, s120, f120), f"120m_{syear if fyear else 'base'}"
            )
            prow += r1
            sprop_rows += r2
    pd.DataFrame(prow).to_csv(odir / "points_probes.csv", index=False)
    pd.DataFrame(sprop_rows).to_csv(odir / "soil_properties.csv", index=False)

    # ---- sub-classes inside each high-Andean class, at both native scales
    sc_cfg = dp["subclass"]
    hi = d.grp_nat.isin(sc_cfg["groups"]).to_numpy()
    t480 = d[hi].reset_index(drop=True)
    sp480 = sets["baseline_spectral"][hi]
    t480 = t480.assign(ndvi_dry=sp480[:, 12], ndvi_wet=sp480[:, 13])
    enc480 = {k: X[hi] for k, X in sets.items() if not k.startswith("baseline") or k == "baseline_spectral"}
    soil480 = soil_all[soil_all.r >= 0] if len(soil_all) else None
    rows, ag, labs480 = subclasses(
        cfg, t480, enc480, ["site", "r", "c"], soil480, "480m", sc_cfg["min_patches"]
    )
    sub_rows += rows
    agree_rows += ag
    save_subclass_labels(t480, ["site", "r", "c"], labs480, odir / "subclass_labels_480m.parquet")
    c = pd.read_parquet(cfg["inputs"] / "fine" / "cells.parquet")
    c = c[c.site.isin(only)].reset_index(drop=True) if only else c
    fsets = fine_features(cfg, c)
    if len(last_layers(fsets)):
        sp = fsets["spectral"][0]
        c = c.assign(ndvi_dry=sp[:, 12], ndvi_wet=sp[:, 13])
        enc = last_layers(fsets) | {"spectral": fsets["spectral"]}
        okc = (
            np.logical_and.reduce([v for _, v in enc.values()]) & c.grp_nat.isin(sc_cfg["groups"]).to_numpy()
        )
        c = c[okc].reset_index(drop=True)
        enc = {k: X[okc] for k, (X, _) in enc.items()}
        soil120 = soil_all[soil_all.segment >= 0] if len(soil_all) else None
        key = ["site", "segment", "i", "j"]
        rows, ag, labs120 = subclasses(cfg, c, enc, key, soil120, "120m", sc_cfg["min_cells"])
        sub_rows += rows
        agree_rows += ag
        save_subclass_labels(c, key, labs120, odir / "subclass_labels_120m.parquet")
    pd.DataFrame(sub_rows).to_csv(odir / "subclasses.csv", index=False)
    pd.DataFrame(agree_rows).to_csv(odir / "subclass_agreement.csv", index=False)

    # ---- console summary
    piv = probes.pivot_table(index="features", columns="target", values="balanced_accuracy").round(2)
    print(f"\nBalanced accuracy of a linear probe, 480 m, 10 km spatial blocks\n{piv.to_string()}")
    a = adj[adj.type.isin(["all", "grassland_savanna", "forest_nonforest"])]
    tab = a.pivot_table(index="features", columns=["pair", "type"], values="official")
    print(
        "\nWhere official and rebuilt IGBP disagree: share siding with the OFFICIAL class (probe trained on"
    )
    print("agreement patches). Read against the spectral baseline: the training set itself tilts the result.")
    print(tab.round(2).to_string())
    if "baseline_spectral" in tab.index:
        print("\nSame, minus the spectral baseline (+ = encoder sides with official more than plain spectra)")
        print((tab - tab.loc["baseline_spectral"]).drop(index="baseline_spectral").round(2).to_string())
    if prow:
        pp = pd.DataFrame(prow)
        pp = pp.pivot_table(index="features", columns=["scale", "points"], values="balanced_accuracy")
        print(f"\nPoints (balanced accuracy)\n{pp.round(2).to_string()}")
    if sprop_rows:
        sp_ = pd.DataFrame(sprop_rows).pivot_table(
            index="features", columns=["scale", "property"], values="r2"
        )
        print(f"\nSoil properties, R² with the catchment held out\n{sp_.round(2).to_string()}")
    if agree_rows:
        ag = pd.DataFrame(agree_rows)
        base = ag.a.str.contains("spectral") | ag.b.str.contains("spectral")
        print("\nDo encoders find the same sub-classes? mean ARI between encoders (480 m), per class")
        print(ag[~base & (ag.scale == "480m")].groupby(["by", "class"]).ari.mean().round(2).to_string())


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "step",
        choices=[
            "sites",
            "inherit",
            "climate",
            "seasons",
            "season_check",
            "hls",
            "s2",
            "s1",
            "verify",
            "points",
            "refs",
            "pack",
            "embed",
            "analyze",
            "dense",
            "fine_refs",
            "atlas",
            "deep",
        ],
    )
    ap.add_argument("--models", default="main", help="main | thor | olmoearth | all | comma-separated names")
    ap.add_argument("--sites", default=None, help="comma-separated site ids (default: all)")
    ap.add_argument("--inputs", default=None, help="folder with <site>/hls_*.tif, patches.parquet (Colab)")
    ap.add_argument("--out", default=None, help="output folder (default data/processed/exp009)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--year", type=int, default=None, help="imagery period other than config `year`")
    ap.add_argument("--amp", action="store_true", default=None)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    ap.add_argument(
        "--config", default=None, help="experiment file (default: EXP009; EXP009b for radar + seasons)"
    )
    a = ap.parse_args()
    if a.device:
        import os

        os.environ["EXP009_DEVICE"] = a.device
    cfg = load_cfg(a.inputs, a.out, a.year, a.config)
    only = a.sites.split(",") if a.sites else None
    if a.step == "embed":
        step_embed(cfg, model_groups(cfg, a.models), only, a.batch_size, a.amp)
    elif a.step == "dense":
        step_dense(cfg, fine_models(cfg, a.models), only, a.batch_size, a.amp)
    elif a.step == "atlas":
        step_atlas(cfg)
    elif a.step == "deep":
        step_deep(cfg, only)
    elif a.step == "analyze":
        step_analyze(cfg)
    elif a.step == "sites":
        step_sites(cfg)
        add_segments(cfg)
    else:
        globals()[f"step_{a.step}"](cfg, only)


if __name__ == "__main__":
    main()
