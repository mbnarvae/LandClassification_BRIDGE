"""EXP007: MODIS Collection 6 land-cover algorithm (Sulla-Menashe et al. 2019) rebuilt for the CO/EC/PE Andes.

Steps (each skips work already on disk; Earth Engine downloads are resumable per batch / tile):
  training_nbar  raw 5-day NBAR (MCD43A4 bands 1–7 + mandatory QA) at the GLanCE STEP sites, per year
                 → data/processed/exp007/training_nbar/<year>/batch_XXX.parquet
  (next: zone_nbar, features, train, predict, hmm, compare)

python scripts/exp007_modis_c6.py training_nbar
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from bridge_lc.config import REPO_ROOT, load_yaml

CFG_PATH = REPO_ROOT / "experiments/exp007_modis_c6_andes/experiment.yaml"
MODIS_SCALE_M = 463.312716528
NBAR = [f"Nadir_Reflectance_Band{b}" for b in range(1, 8)]
QA = [f"BRDF_Albedo_Band_Mandatory_Quality_Band{b}" for b in range(1, 8)]


def load_cfg() -> dict:
    cfg = load_yaml(CFG_PATH)
    cfg["out"] = REPO_ROOT / "data/processed/exp007"
    cfg["out"].mkdir(parents=True, exist_ok=True)
    return cfg


def ee_init(cfg: dict):
    import ee

    ee.Initialize(project=cfg["earth_engine"]["project"])
    return ee


def sample_doys(step: int) -> list[int]:
    """Day-of-year sampling grid of the paper: every ``step`` days from 1 January (73 dates for 5 days)."""
    return list(range(1, 366, step))


def nbar_stack(ee, cfg: dict, year: int):
    """One image per year: for each sampled date, the 7 NBAR bands and 7 QA bands (73 × 14 = 1022 bands).

    Band names: ``<k>_<band>`` with k = index of the date in ``sample_doys`` (missing dates → masked).
    """
    nb = cfg["nbar"]
    col = ee.ImageCollection(nb["collection"]).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    empty = ee.Image.constant([0] * 14).rename(NBAR + QA).updateMask(0).toInt16()
    imgs = []
    for doy in sample_doys(nb["step_days"]):
        day = ee.Date(f"{year}-01-01").advance(doy - 1, "day")
        sel = col.filterDate(day, day.advance(1, "day"))
        imgs.append(
            ee.Image(ee.Algorithms.If(sel.size().gt(0), sel.first().select(NBAR + QA).toInt16(), empty))
        )
    return ee.ImageCollection(imgs).toBands()


def step_training_nbar(cfg: dict, batch_size: int = 1000) -> None:
    import pandas as pd

    ee = ee_init(cfg)
    tr = cfg["training"]
    g = pd.read_parquet(Path(tr["source"]).expanduser())
    sites = g[g.Dataset_Code.isin(tr["dataset_codes"])].drop_duplicates("ID")[["ID", "Lon", "Lat"]]
    years = range(min(cfg["years"]) - cfg["nbar"]["training_years_mean"] + 1, max(cfg["years"]) + 1)
    print(f"{len(sites)} STEP sites, years {years.start}–{years.stop - 1}", flush=True)
    for year in years:
        ydir = cfg["out"] / "training_nbar" / str(year)
        ydir.mkdir(parents=True, exist_ok=True)
        stack = nbar_stack(ee, cfg, year)
        for b, start in enumerate(range(0, len(sites), batch_size)):
            path = ydir / f"batch_{b:03d}.parquet"
            if path.exists():
                continue
            chunk = sites.iloc[start : start + batch_size]
            fc = ee.FeatureCollection(
                [
                    ee.Feature(ee.Geometry.Point([float(x), float(y)]), {"ID": int(i)})
                    for x, y, i in zip(chunk.Lon, chunk.Lat, chunk.ID, strict=True)
                ]
            )
            for attempt in range(4):
                try:
                    t0 = time.time()
                    res = stack.reduceRegions(fc, ee.Reducer.first(), scale=MODIS_SCALE_M).getInfo()
                    break
                except Exception as e:  # transient EE errors (timeouts, quota): back off and retry
                    if attempt == 3:
                        raise
                    print(f"    retry {attempt + 1}: {str(e)[:120]}", flush=True)
                    time.sleep(30 * (attempt + 1))
            df = pd.DataFrame([f["properties"] for f in res["features"]])
            df.to_parquet(path)
            print(f"  {year} batch {b}: {len(df)} sites in {time.time() - t0:.0f} s", flush=True)


GRID_DEG = 1 / 240  # ≈ 463 m, the MODIS 500 m grid spacing, in EPSG:4326
TILE_PX = 128  # 128 × 128 px × 1022 int16 bands ≈ 33 MB per request (computePixels limit ≈ 48 MB)


def zone_grid(cfg: dict):
    """EXP006 zone (≥ 1500 m, CO/EC/PE) resampled (nearest) to the 1/240° grid → (mask, x0, y0)."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(REPO_ROOT / cfg["zone"]["raster"]) as src:
        b = src.bounds
        x0, y0 = np.floor(b.left / GRID_DEG) * GRID_DEG, np.ceil(b.top / GRID_DEG) * GRID_DEG
        w = int(np.ceil((b.right - x0) / GRID_DEG))
        h = int(np.ceil((y0 - b.bottom) / GRID_DEG))
        zone = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)  # approx. alignment at the edges
    return zone > 0, float(x0), float(y0)


def fetch_tile(ee, image, x0: float, y0: float, ti: int, tj: int):
    """One TILE_PX × TILE_PX block of ``image`` on the 1/240° grid as a structured numpy array."""
    import time

    req = {
        "expression": image,
        "fileFormat": "NPY",  # raw bytes: the 1022-field header exceeds numpy's default max_header_size
        "grid": {
            "dimensions": {"width": TILE_PX, "height": TILE_PX},
            "affineTransform": {
                "scaleX": GRID_DEG,
                "shearX": 0,
                "translateX": x0 + tj * TILE_PX * GRID_DEG,
                "shearY": 0,
                "scaleY": -GRID_DEG,
                "translateY": y0 - ti * TILE_PX * GRID_DEG,
            },
            "crsCode": "EPSG:4326",
        },
    }
    for attempt in range(5):
        try:
            import io

            import numpy as np

            raw = ee.data.computePixels(req)
            return np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=1_000_000)
        except Exception as e:  # rate limits / transient errors
            if attempt == 4:
                raise
            time.sleep(20 * (attempt + 1))
            print(f"    tile {ti},{tj} retry {attempt + 1}: {str(e)[:100]}", flush=True)


def step_zone_nbar(cfg: dict, workers: int = 6) -> None:
    """Raw 5-day NBAR + QA for every zone pixel, per year and tile → zone_nbar/<year>/tile_<i>_<j>.npz."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import numpy as np

    ee = ee_init(cfg)
    zone, x0, y0 = zone_grid(cfg)
    H, W = zone.shape
    tiles = [
        (i, j)
        for i in range(int(np.ceil(H / TILE_PX)))
        for j in range(int(np.ceil(W / TILE_PX)))
        if zone[i * TILE_PX : (i + 1) * TILE_PX, j * TILE_PX : (j + 1) * TILE_PX].any()
    ]
    print(f"grid {H}×{W} px, {int(zone.sum())} zone pixels, {len(tiles)} tiles with zone", flush=True)
    T = len(sample_doys(cfg["nbar"]["step_days"]))
    for year in cfg["years"]:
        ydir = cfg["out"] / "zone_nbar" / str(year)
        ydir.mkdir(parents=True, exist_ok=True)
        image = nbar_stack(ee, cfg, year).unmask(-32768)
        todo = [t for t in tiles if not (ydir / f"tile_{t[0]:03d}_{t[1]:03d}.npz").exists()]
        t0 = time.time()

        def work(t, image=image, ydir=ydir):
            i, j = t
            arr = fetch_tile(ee, image, x0, y0, i, j)
            m = zone[i * TILE_PX : (i + 1) * TILE_PX, j * TILE_PX : (j + 1) * TILE_PX]
            m = np.pad(m, ((0, TILE_PX - m.shape[0]), (0, TILE_PX - m.shape[1])))
            rows, cols = np.nonzero(m)
            names = arr.dtype.names
            cube = np.stack([arr[n] for n in names], axis=-1)[rows, cols].reshape(len(rows), T, 14)
            np.savez_compressed(
                ydir / f"tile_{i:03d}_{j:03d}.npz",
                row=(rows + i * TILE_PX).astype(np.int32),
                col=(cols + j * TILE_PX).astype(np.int32),
                nbar=cube[..., :7].astype(np.int16),
                qa=np.clip(cube[..., 7:], 0, 255).astype(np.uint8),
            )
            return len(rows)

        done = 0
        with ThreadPoolExecutor(workers) as ex:
            for f in as_completed([ex.submit(work, t) for t in todo]):
                f.result()
                done += 1
                if done % 25 == 0 or done == len(todo):
                    print(f"  {year}: {done}/{len(todo)} tiles, {time.time() - t0:.0f} s", flush=True)


STEPS = ["training_nbar", "zone_nbar"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS)
    args = ap.parse_args()
    cfg = load_cfg()
    globals()[f"step_{args.step}"](cfg)


if __name__ == "__main__":
    main()
