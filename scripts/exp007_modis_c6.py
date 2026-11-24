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


def reflectance(nbar, qa=None):
    """int16 NBAR (…, 7) → reflectance with NaN where fill (−32768 / 32767) or QA > 1 (no valid inversion)."""
    import numpy as np

    r = nbar.astype("float32")
    bad = (nbar == -32768) | (nbar == 32767)
    if qa is not None:
        bad |= qa > 1
    r[bad] = np.nan
    return r * 1e-4


def step_features(cfg: dict) -> None:
    """67 annual features (Table S5 + §2.1) for the training sites and every zone pixel and year."""
    import glob

    import numpy as np
    import pandas as pd

    from bridge_lc.features.modis_c6 import annual_features, feature_names

    nb = cfg["nbar"]
    kw = {"lam": nb["whittaker_lambda"], "snow_ndsi": nb["snow_ndsi"], "snow_free_min": nb["snow_free_min"]}
    names = feature_names()
    # training sites
    tpath = cfg["out"] / "training_features.parquet"
    if not tpath.exists():
        parts = []
        for ydir in sorted((cfg["out"] / "training_nbar").iterdir()):
            d = pd.concat([pd.read_parquet(f) for f in sorted(ydir.glob("*.parquet"))], ignore_index=True)
            dates = sorted({c[:10] for c in d.columns if c != "ID"})
            nbar = np.stack(
                [d[[f"{t}_Nadir_Reflectance_Band{b}" for t in dates]].to_numpy(float) for b in range(1, 8)],
                -1,
            )
            qa = np.stack(
                [
                    d[[f"{t}_BRDF_Albedo_Band_Mandatory_Quality_Band{b}" for t in dates]].to_numpy(float)
                    for b in range(1, 8)
                ],
                -1,
            )
            r = nbar * 1e-4
            r[np.isnan(nbar) | (qa > 1)] = np.nan
            f = pd.DataFrame(annual_features(r, **kw), columns=names)
            f.insert(0, "n_valid", (~np.isnan(r[..., 1])).sum(1))
            f.insert(0, "year", int(ydir.name))
            f.insert(0, "ID", d.ID.to_numpy())
            parts.append(f)
            print(f"  training {ydir.name}: {len(f)} sites", flush=True)
        pd.concat(parts, ignore_index=True).to_parquet(tpath)
    # zone pixels, per year and tile
    for ydir in sorted((cfg["out"] / "zone_nbar").iterdir()):
        odir = cfg["out"] / "zone_features" / ydir.name
        odir.mkdir(parents=True, exist_ok=True)
        files = [f for f in sorted(glob.glob(str(ydir / "*.npz"))) if not (odir / Path(f).name).exists()]
        t0 = time.time()
        for n, f in enumerate(files, 1):
            z = np.load(f)
            r = reflectance(z["nbar"])
            np.savez_compressed(
                odir / Path(f).name,
                row=z["row"],
                col=z["col"],
                features=annual_features(r, **kw).astype("float32"),
                n_valid=(~np.isnan(r[..., 1])).sum(1).astype("int16"),
            )
            if n % 50 == 0 or n == len(files):
                print(f"  zone {ydir.name}: {n}/{len(files)} tiles, {time.time() - t0:.0f} s", flush=True)


def training_table(cfg: dict):
    """STEP site-years (no change) 2016–2020 with 3-year mean features and node labels."""
    import pandas as pd

    from bridge_lc.data.glance_lccs import NODES, node_labels
    from bridge_lc.features.modis_c6 import feature_names

    names = feature_names()
    tr, k = cfg["training"], cfg["nbar"]["training_years_mean"]
    g = pd.read_parquet(Path(tr["source"]).expanduser())
    s = g[g.Dataset_Code.isin(tr["dataset_codes"])]
    f = pd.read_parquet(cfg["out"] / "training_features.parquet")
    v = pd.read_parquet(cfg["out"] / "training_vcf.parquet").rename(
        columns={"Percent_Tree_Cover": "vcf_tree", "Percent_NonVegetated": "vcf_nonveg"}
    )
    parts = []
    for Y in cfg["years"]:
        seg = s[(s.Start_Year <= Y) & (s.End_Year >= Y) & (~s.Change | (s.Segment_Type == 0))]
        seg = seg.drop_duplicates("ID").assign(year=Y)
        fm = f[f.year.between(Y - k + 1, Y)].groupby("ID")[names].mean().reset_index()  # paper §2.2
        parts.append(seg.merge(fm, on="ID"))
    sy = pd.concat(parts, ignore_index=True).merge(
        v[["ID", "year", "vcf_tree", "vcf_nonveg"]], on=["ID", "year"], how="left"
    )
    lab = pd.DataFrame(
        [
            node_labels(
                {
                    "L1": r.Glance_Class_ID_level1,
                    "L2": r.Glance_Class_ID_level2,
                    "Leaf_Type": r.Leaf_Type,
                    "Veg_Density": r.Veg_Density,
                    "Veg_Modifier": r.Veg_Modifier,
                    "vcf_tree": r.vcf_tree,
                    "vcf_nonveg": r.vcf_nonveg,
                }
            )
            for r in sy.itertuples()
        ],
        index=sy.index,
    )
    # each node only on the sites of its parent class (paper §2.2: "only sites with attributes relevant")
    lab.loc[lab.canopy_ground != "groundcover_dense", "ground_dense"] = None
    lab.loc[lab.canopy_ground != "groundcover_sparse", "ground_sparse"] = None
    lab.loc[lab.land_type != "vegetated", [n for n in NODES if n not in ("land_type", "urban")]] = None
    return sy, lab, names


VARIANT_NODES = ["canopy_ground", "land_use_tree"]


def relabel_vcf_trees(sy, lab):
    """Label variant (review 2026-11-20): GLanCE herbaceous / shrub sites with 10–60 % VCF tree cover become
    open (≥ 30 %) or sparse forest, as the LCCS tree-cover definitions say; agricultural ones become
    forest / cropland mosaics."""
    import numpy as np

    l1 = sy.Glance_Class_ID_level1
    t = sy.vcf_tree
    sel = (
        l1.isin([6, 7]).to_numpy() & (lab.land_type == "vegetated").to_numpy() & t.between(10, 60).to_numpy()
    )
    lab = lab.copy()
    lab.loc[sel, "canopy_ground"] = np.where(t[sel] >= 30, "tree_open", "tree_sparse")
    crop = (sy.Glance_Class_ID_level2 == 12) | sy.Veg_Modifier.fillna("").str.contains("Cropland")
    lab.loc[sel, "land_use_tree"] = np.where(crop[sel], "forest_cropland_mosaic", "natural_open_forest")
    print(
        f"  vcf_trees variant: {int(sel.sum())} herbaceous / shrub site-years relabelled "
        "as open / sparse forest"
    )
    return lab


def step_variant(cfg: dict) -> None:
    """Retrain and re-predict only the canopy / land-use-tree nodes with the vcf_trees labels."""
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold

    from bridge_lc.data.glance_lccs import NODES

    sy, lab, names = training_table(cfg)
    lab = relabel_vcf_trees(sy, lab)
    vdir = cfg["out"] / "models" / "vcf_trees"
    vdir.mkdir(parents=True, exist_ok=True)
    med = pd.read_csv(cfg["out"] / "models" / "feature_medians.csv", index_col=0).iloc[:, 0]
    blocks = (np.floor(sy.Lon / 10) * 100 + np.floor(sy.Lat / 10)).to_numpy()
    models = {}
    for node in VARIANT_NODES:
        ok = lab[node].notna().to_numpy()
        X = sy.loc[ok, names].fillna(med).to_numpy("float32")
        y = lab.loc[ok, node].to_numpy()
        pred = np.empty_like(y)
        for tr, te in GroupKFold(5).split(X, y, blocks[ok]):
            pred[te] = RandomForestClassifier(500, n_jobs=-1, random_state=0).fit(X[tr], y[tr]).predict(X[te])
        c = pd.crosstab(pd.Series(y, name="reference"), pd.Series(pred, name="predicted"))
        c.to_csv(vdir / f"cv_confusion_{node}.csv")
        rec = {k: round(float(c.loc[k].get(k, 0) / c.loc[k].sum()), 3) for k in c.index}
        print(
            f"  {node}: n={ok.sum()}, spatial-CV accuracy {(pred == y).mean():.3f}, recall {rec}", flush=True
        )
        models[node] = RandomForestClassifier(500, n_jobs=-1, random_state=0).fit(X, y)
        joblib.dump(models[node], vdir / f"{node}.joblib", compress=3)
    medv = med.to_numpy("float32")
    for ydir in sorted((cfg["out"] / "zone_features").iterdir()):
        odir = cfg["out"] / "posteriors_vcf_trees" / ydir.name
        odir.mkdir(parents=True, exist_ok=True)
        for f in sorted(ydir.glob("*.npz")):
            if (odir / f.name).exists():
                continue
            z = np.load(f)
            X = np.where(np.isnan(z["features"]), medv, z["features"])
            post = {}
            for n, m in models.items():
                p = m.predict_proba(X)
                full = np.zeros((len(X), len(NODES[n])), "float16")
                for j, cl in enumerate(m.classes_):
                    full[:, NODES[n].index(cl)] = p[:, j]
                post[n] = full
            np.savez_compressed(odir / f.name, **post)
        print(f"  predicted {ydir.name}", flush=True)


def step_train(cfg: dict) -> None:
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold

    from bridge_lc.data.glance_lccs import NODES

    sy, lab, names = training_table(cfg)
    med = sy[names].median()
    mdir = cfg["out"] / "models"
    mdir.mkdir(exist_ok=True)
    med.to_csv(mdir / "feature_medians.csv")
    blocks = (np.floor(sy.Lon / 10) * 100 + np.floor(sy.Lat / 10)).to_numpy()  # 10° spatial blocks
    n_trees = cfg["random_forest"]["n_estimators"]
    rows = []
    for node in NODES:
        ok = lab[node].notna().to_numpy()
        X = sy.loc[ok, names].fillna(med).to_numpy("float32")
        y = lab.loc[ok, node].to_numpy()
        pred = np.empty_like(y)
        for tr, te in GroupKFold(5).split(X, y, blocks[ok]):
            m = RandomForestClassifier(n_trees, n_jobs=-1, random_state=0).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        acc = float((pred == y).mean())
        per = pd.crosstab(pd.Series(y, name="reference"), pd.Series(pred, name="predicted"))
        per.to_csv(mdir / f"cv_confusion_{node}.csv")
        m = RandomForestClassifier(n_trees, n_jobs=-1, random_state=0).fit(X, y)
        joblib.dump(m, mdir / f"{node}.joblib", compress=3)
        rows.append(
            {"node": node, "n": int(ok.sum()), "classes": len(set(y)), "spatial_cv_accuracy": round(acc, 3)}
        )
        print(f"  {node:16s} n={ok.sum():6d} spatial-CV accuracy {acc:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(cfg["out"] / "cv_accuracy.csv", index=False)


def step_predict(cfg: dict) -> None:
    """Posterior probabilities per node, zone pixel and year → posteriors/<year>/tile.npz (float16)."""
    import joblib
    import numpy as np
    import pandas as pd

    from bridge_lc.data.glance_lccs import NODES

    mdir = cfg["out"] / "models"
    med = pd.read_csv(mdir / "feature_medians.csv", index_col=0).iloc[:, 0].to_numpy("float32")
    models = {n: joblib.load(mdir / f"{n}.joblib") for n in NODES}
    for ydir in sorted((cfg["out"] / "zone_features").iterdir()):
        odir = cfg["out"] / "posteriors" / ydir.name
        odir.mkdir(parents=True, exist_ok=True)
        files = [f for f in sorted(ydir.glob("*.npz")) if not (odir / f.name).exists()]
        t0 = time.time()
        for i, f in enumerate(files, 1):
            z = np.load(f)
            X = np.where(np.isnan(z["features"]), med, z["features"])
            post = {}
            for n, m in models.items():
                p = m.predict_proba(X)
                full = np.zeros((len(X), len(NODES[n])), "float16")  # columns in NODES order
                for j, c in enumerate(m.classes_):
                    full[:, NODES[n].index(c)] = p[:, j]
                post[n] = full
            np.savez_compressed(odir / f.name, row=z["row"], col=z["col"], snow=z["features"][:, -1], **post)
            if i % 50 == 0 or i == len(files):
                print(f"  {ydir.name}: {i}/{len(files)} tiles, {time.time() - t0:.0f} s", flush=True)


def hmm_smooth(post, stay: float):
    """Forward–backward over years: post (P, Y, K) class posteriors as emissions → smoothed (P, Y, K)."""
    import numpy as np

    P, Y, K = post.shape
    A = np.full((K, K), (1 - stay) / max(K - 1, 1))
    np.fill_diagonal(A, stay)
    e = np.clip(post.astype("float64"), 1e-6, None)
    fwd = np.empty_like(e)
    bwd = np.ones_like(e)
    fwd[:, 0] = e[:, 0] / e[:, 0].sum(1, keepdims=True)
    for t in range(1, Y):
        f = (fwd[:, t - 1] @ A) * e[:, t]
        fwd[:, t] = f / f.sum(1, keepdims=True)
    for t in range(Y - 2, -1, -1):
        b = (bwd[:, t + 1] * e[:, t + 1]) @ A.T
        bwd[:, t] = b / b.sum(1, keepdims=True)
    s = fwd * bwd
    return s / s.sum(2, keepdims=True)


def step_hmm(cfg: dict) -> None:
    """HMM per node over the years; node decisions → LCCS1/2/3 → IGBP GeoTIFFs per year (1/240° grid)."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    from bridge_lc.data.glance_lccs import NODES, combine_lccs_arrays
    from bridge_lc.data.modis_lc import lccs_to_igbp

    zone, x0, y0 = zone_grid(cfg)
    years = [int(y) for y in sorted(p.name for p in (cfg["out"] / "posteriors").iterdir())]
    stay = cfg["hmm"]["stay_probability"]
    T = len(sample_doys(cfg["nbar"]["step_days"]))
    maps = {
        (lay, y): np.full(zone.shape, 255, np.uint8)
        for lay in ("LC_Type1", "LC_Prop1", "LC_Prop2", "LC_Prop3")
        for y in years
    }
    tiles = sorted(p.name for p in (cfg["out"] / "posteriors" / str(years[0])).glob("*.npz"))
    use_vcf = cfg["run"] == "vcf"
    if use_vcf:  # Bayes: posterior ∝ RF posterior / training class frequency × prior(class | VCF)
        pr = np.load(cfg["out"] / "models" / "canopy_prior.npz")
        vz = np.load(cfg["out"] / "vcf_mean_zone.npz")
        tb = np.clip(
            np.digitize(np.nan_to_num(vz["tree"], nan=0), VCF_TREE_BINS) - 1, 0, len(VCF_TREE_BINS) - 2
        )
        nb = np.clip(
            np.digitize(np.nan_to_num(vz["nonveg"], nan=0), VCF_NONVEG_BINS) - 1, 0, len(VCF_NONVEG_BINS) - 2
        )
    min_valid = cfg["hmm"]["min_valid_dates"]
    for name in tiles:
        zs = [np.load(cfg["out"] / "posteriors" / str(y) / name) for y in years]
        row, col = zs[0]["row"], zs[0]["col"]
        nv = np.stack([np.load(cfg["out"] / "zone_features" / str(y) / name)["n_valid"] for y in years], 1)
        empty = nv < min_valid  # (P, Y): a year without enough clear NBAR dates carries no information
        never = empty.all(1)
        dec = {}
        for n in NODES:
            post = np.stack([z[n] for z in zs], 1).astype("float64")  # (P, Y, K)
            if cfg["run"] == "vcftrees" and n in VARIANT_NODES:
                post = np.stack(
                    [np.load(cfg["out"] / "posteriors_vcf_trees" / str(y) / name)[n] for y in years], 1
                ).astype("float64")
            if use_vcf and n == "canopy_ground":
                prior = pr["prior"][tb[row, col], nb[row, col]]  # (P, K)
                post = post / pr["train_freq"] * prior[:, None, :]
                post /= post.sum(2, keepdims=True)
            post = np.where(empty[:, :, None], 1.0 / post.shape[2], post)  # uninformative emission
            sm = hmm_smooth(post, stay)
            dec[n] = sm.argmax(2)
        for t, y in enumerate(years):
            tundra = zs[t]["snow"] >= 2 / 3 * T  # snow ≥ 8 months (LCCS3 tundra)
            p1, p2, p3 = combine_lccs_arrays({n: dec[n][:, t] for n in NODES}, tundra)
            for lay, v in (
                ("LC_Prop1", p1),
                ("LC_Prop2", p2),
                ("LC_Prop3", p3),
                ("LC_Type1", lccs_to_igbp(p1, p2, p3)),
            ):
                maps[(lay, y)][row, col] = np.where(never, 255, v)  # no clear data in any year
    odir = cfg["out"] / "maps"
    odir.mkdir(exist_ok=True)
    prof = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "height": zone.shape[0],
        "width": zone.shape[1],
        "crs": "EPSG:4326",
        "transform": from_origin(x0, y0, GRID_DEG, GRID_DEG),
        "nodata": 255,
        "compress": "deflate",
    }
    for (lay, y), arr in maps.items():
        with rasterio.open(odir / f"{cfg['map_prefix']}_{lay}_{y}.tif", "w", **prof) as dst:
            dst.write(arr, 1)
    print(f"maps for {years} in {odir}")


VCF_TREE_BINS = [0, 5, 10, 20, 30, 45, 60, 80, 101]
VCF_NONVEG_BINS = [0, 10, 30, 60, 90, 101]


def vcf_mean_image(ee, cfg: dict):
    p = cfg["priors"]["canopy_ground"]
    col = ee.ImageCollection("MODIS/061/MOD44B").filterDate(
        f"{p['years'][0]}-01-01", f"{p['years'][1] + 1}-01-01"
    )
    return col.select(["Percent_Tree_Cover", "Percent_NonVegetated"]).mean()


def step_vcf_prior(cfg: dict) -> None:
    """Canopy / ground-cover prior (paper §2.3): MOD44B multi-year mean at the sites and the zone grid, and
    P(class | tree-cover bin, non-vegetated bin) estimated from the STEP training labels."""
    import io

    import numpy as np
    import pandas as pd

    ee = ee_init(cfg)
    img = vcf_mean_image(ee, cfg)
    mdir = cfg["out"] / "models"
    # sites
    spath = cfg["out"] / "vcf_mean_sites.parquet"
    if not spath.exists():
        g = pd.read_parquet(Path(cfg["training"]["source"]).expanduser())
        s = g[g.Dataset_Code.isin(cfg["training"]["dataset_codes"])].drop_duplicates("ID")[
            ["ID", "Lon", "Lat"]
        ]
        rows = []
        for start in range(0, len(s), 2500):
            ch = s.iloc[start : start + 2500]
            fc = ee.FeatureCollection(
                [
                    ee.Feature(ee.Geometry.Point([float(x), float(y)]), {"ID": int(i)})
                    for x, y, i in zip(ch.Lon, ch.Lat, ch.ID, strict=True)
                ]
            )
            rows += [
                f["properties"]
                for f in img.reduceRegions(fc, ee.Reducer.first(), scale=231.656).getInfo()["features"]
            ]
        pd.DataFrame(rows).to_parquet(spath)
    # zone grid
    zpath = cfg["out"] / "vcf_mean_zone.npz"
    if not zpath.exists():
        zone, x0, y0 = zone_grid(cfg)
        H, W = zone.shape
        tree = np.full((H, W), np.nan, "float32")
        nonveg = np.full((H, W), np.nan, "float32")
        tile = 512
        im = img.unmask(-1).toFloat()
        for i in range(0, H, tile):
            for j in range(0, W, tile):
                if not zone[i : i + tile, j : j + tile].any():
                    continue
                req = {
                    "expression": im,
                    "fileFormat": "NPY",
                    "grid": {
                        "dimensions": {"width": tile, "height": tile},
                        "affineTransform": {
                            "scaleX": GRID_DEG,
                            "shearX": 0,
                            "translateX": x0 + j * GRID_DEG,
                            "shearY": 0,
                            "scaleY": -GRID_DEG,
                            "translateY": y0 - i * GRID_DEG,
                        },
                        "crsCode": "EPSG:4326",
                    },
                }
                a = np.load(io.BytesIO(ee.data.computePixels(req)), allow_pickle=False)
                h, w = min(tile, H - i), min(tile, W - j)
                tree[i : i + h, j : j + w] = a["Percent_Tree_Cover"][:h, :w]
                nonveg[i : i + h, j : j + w] = a["Percent_NonVegetated"][:h, :w]
        tree[tree < 0], nonveg[nonveg < 0] = np.nan, np.nan
        np.savez_compressed(zpath, tree=tree, nonveg=nonveg)
    # prior table from the training labels
    from bridge_lc.data.glance_lccs import NODES

    sy, lab, _ = training_table(cfg)
    v = pd.read_parquet(spath)
    d = sy[["ID"]].join(lab["canopy_ground"]).merge(v, on="ID").dropna()
    classes = NODES["canopy_ground"]
    tb = np.digitize(d.Percent_Tree_Cover, VCF_TREE_BINS) - 1
    nb = np.digitize(d.Percent_NonVegetated, VCF_NONVEG_BINS) - 1
    counts = np.ones((len(VCF_TREE_BINS) - 1, len(VCF_NONVEG_BINS) - 1, len(classes)))  # Laplace +1
    for t, n, c in zip(tb, nb, d.canopy_ground, strict=True):
        counts[t, n, classes.index(c)] += 1
    prior = counts / counts.sum(-1, keepdims=True)
    prior = np.maximum(prior, cfg["priors"]["minimum_probability"])
    prior /= prior.sum(-1, keepdims=True)
    freq = d.canopy_ground.value_counts(normalize=True).reindex(classes).fillna(1e-3).to_numpy()
    np.savez(mdir / "canopy_prior.npz", prior=prior, train_freq=freq, classes=np.array(classes))
    print(
        f"prior table from {len(d)} site-years; tree-cover bins {VCF_TREE_BINS}, "
        f"non-veg bins {VCF_NONVEG_BINS}"
    )
    for t in range(prior.shape[0]):
        print(
            f"  tree {VCF_TREE_BINS[t]:>3}–{VCF_TREE_BINS[t + 1]:<3}%:",
            np.round(prior[t, 1], 2),
            "(non-veg 10–30 %)",
        )


def step_official(cfg: dict) -> None:
    """Official MCD12Q1 (C6.1) LC_Type1 + LC_Prop1–3 per year, same 1/240° grid → maps/official_*.tif."""
    import io

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    ee = ee_init(cfg)
    zone, x0, y0 = zone_grid(cfg)
    H, W = zone.shape
    layers = ["LC_Type1", "LC_Prop1", "LC_Prop2", "LC_Prop3"]
    odir = cfg["out"] / "maps"
    odir.mkdir(exist_ok=True)
    tile = 512
    for y in cfg["years"]:
        if all((odir / f"official_{lay}_{y}.tif").exists() for lay in layers):
            continue
        img = (
            ee.ImageCollection(cfg["compare"]["official"]).filterDate(f"{y}-01-01", f"{y + 1}-01-01").first()
        )
        img = img.select(layers).unmask(255).toUint8()
        out = {lay: np.full((H, W), 255, np.uint8) for lay in layers}
        for i in range(0, H, tile):
            for j in range(0, W, tile):
                if not zone[i : i + tile, j : j + tile].any():
                    continue
                req = {
                    "expression": img,
                    "fileFormat": "NPY",
                    "grid": {
                        "dimensions": {"width": tile, "height": tile},
                        "affineTransform": {
                            "scaleX": GRID_DEG,
                            "shearX": 0,
                            "translateX": x0 + j * GRID_DEG,
                            "shearY": 0,
                            "scaleY": -GRID_DEG,
                            "translateY": y0 - i * GRID_DEG,
                        },
                        "crsCode": "EPSG:4326",
                    },
                }
                arr = np.load(io.BytesIO(ee.data.computePixels(req)), allow_pickle=False)
                h, w = min(tile, H - i), min(tile, W - j)
                m = zone[i : i + h, j : j + w]
                for lay in layers:
                    out[lay][i : i + h, j : j + w][m] = arr[lay][:h, :w][m]
        prof = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "height": H,
            "width": W,
            "crs": "EPSG:4326",
            "transform": from_origin(x0, y0, GRID_DEG, GRID_DEG),
            "nodata": 255,
            "compress": "deflate",
        }
        for lay in layers:
            with rasterio.open(odir / f"official_{lay}_{y}.tif", "w", **prof) as dst:
                dst.write(out[lay], 1)
        print(f"  official {y} done", flush=True)


IGBP_NAMES = {
    1: "ENF",
    2: "EBF",
    3: "DNF",
    4: "DBF",
    5: "Mixed forest",
    6: "Closed shrub",
    7: "Open shrub",
    8: "Woody savanna",
    9: "Savanna",
    10: "Grassland",
    11: "Perm. wetland",
    12: "Cropland",
    13: "Urban",
    14: "Crop/natural mosaic",
    15: "Snow/ice",
    16: "Barren",
    17: "Water",
}


def step_compare(cfg: dict) -> None:
    """Rebuilt vs official MCD12Q1 (pixels), and both vs the national maps at the EXP006 GLanCE points."""
    import pandas as pd
    import rasterio

    mdir, out = cfg["out"] / "maps", cfg["out"] / "compare" / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    rows, conf_all = [], []
    for y in cfg["years"]:
        for lay in ("LC_Type1", "LC_Prop1", "LC_Prop2", "LC_Prop3"):
            with (
                rasterio.open(mdir / f"{cfg['map_prefix']}_{lay}_{y}.tif") as a,
                rasterio.open(mdir / f"official_{lay}_{y}.tif") as b,
            ):
                ours, off = a.read(1), b.read(1)
            ok = (ours != 255) & (off != 255)
            rows.append(
                {
                    "year": y,
                    "layer": lay,
                    "pixels": int(ok.sum()),
                    "agreement": float((ours[ok] == off[ok]).mean()),
                }
            )
            if lay == "LC_Type1":
                c = pd.crosstab(pd.Series(off[ok], name="official"), pd.Series(ours[ok], name="rebuilt"))
                conf_all.append(c)
                if y == 2018:
                    c.rename(index=IGBP_NAMES, columns=IGBP_NAMES).to_csv(out / "igbp_confusion_2018.csv")
                    area = (
                        pd.DataFrame(
                            {
                                "official_%": pd.Series(off[ok]).value_counts(normalize=True) * 100,
                                "rebuilt_%": pd.Series(ours[ok]).value_counts(normalize=True) * 100,
                            }
                        )
                        .fillna(0)
                        .round(2)
                    )
                    area.index = area.index.map(IGBP_NAMES)
                    area.sort_values("official_%", ascending=False).to_csv(out / "igbp_area_2018.csv")
    agr = pd.DataFrame(rows)
    agr.to_csv(out / "agreement_by_year.csv", index=False)
    # at the EXP006 GLanCE points (no-change, zone): national group vs official vs rebuilt IGBP (2018)
    pts = pd.read_parquet(REPO_ROOT / "data/processed/exp006/points_compare.parquet")
    with (
        rasterio.open(mdir / "official_LC_Type1_2018.tif") as b,
        rasterio.open(mdir / f"{cfg['map_prefix']}_LC_Type1_2018.tif") as a,
    ):
        xy = list(
            zip(pts.lon if "lon" in pts else pts.Lon, pts.lat if "lat" in pts else pts.Lat, strict=True)
        )
        pts["igbp_official"] = [v[0] for v in b.sample(xy)]
        pts["igbp_rebuilt"] = [v[0] for v in a.sample(xy)]
    pts = pts[(pts.igbp_official != 255)]
    for src in ("igbp_official", "igbp_rebuilt"):
        t = (
            pd.crosstab(pts.grp_nat.fillna("(no map)"), pts[src].map(IGBP_NAMES), normalize="index")
            .mul(100)
            .round(1)
        )
        t.to_csv(out / f"national_group_vs_{src}_2018.csv")
    pts[["country", "elev_m", "l1", "l2", "grp_nat", "igbp_official", "igbp_rebuilt"]].to_parquet(
        out / "points_igbp_2018.parquet"
    )
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(agr.pivot(index="layer", columns="year", values="agreement").round(3))
        print("\nIGBP area 2018 (% of zone)\n", pd.read_csv(out / "igbp_area_2018.csv", index_col=0))
        for src in ("igbp_official", "igbp_rebuilt"):
            print(
                f"\nNational group → {src} (row %, GLanCE points 2018)\n",
                pd.read_csv(out / f"national_group_vs_{src}_2018.csv", index_col=0),
            )


def step_glaciers(cfg: dict) -> None:
    """Snow / ice check against an independent, year-matched reference: ESA WorldCover (class 70, 10 m) as a
    fraction on the 1/240° grid, compared with official and rebuilt IGBP 15 → compare/glaciers_<year>.csv."""
    import io

    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import from_bounds

    g = cfg["glaciers"]
    ee = ee_init(cfg)
    zone, x0, y0 = zone_grid(cfg)
    H, W = zone.shape
    t = TILE_PX
    dem_src = rasterio.open(REPO_ROOT / g["dem"])
    for year, asset in g["worldcover"].items():
        path = cfg["out"] / "maps" / f"worldcover_snowpct_{year}.tif"
        if not path.exists():
            img = ee.ImageCollection(asset).first().eq(g["snow_class"]).unmask(0).multiply(100).toFloat()
            frac = img.reduceResolution(ee.Reducer.mean(), maxPixels=4096).rename("snow")
            out = np.full((H, W), 255, np.uint8)
            for i in range(0, H, t):
                for j in range(0, W, t):
                    m = zone[i : i + t, j : j + t]
                    if not m.any():
                        continue
                    bx = (
                        x0 + j * GRID_DEG,
                        y0 - (i + t) * GRID_DEG,
                        x0 + (j + t) * GRID_DEG,
                        y0 - i * GRID_DEG,
                    )
                    win = from_bounds(*bx, dem_src.transform)
                    dem = dem_src.read(1, window=win, boundless=True, fill_value=-9999)
                    h, w = m.shape
                    if dem.size == 0 or dem.max() < g["min_elevation_m"]:
                        out[i : i + h, j : j + w][m] = 0
                        continue
                    req = {
                        "expression": frac,
                        "fileFormat": "NPY",
                        "grid": {
                            "dimensions": {"width": t, "height": t},
                            "affineTransform": {
                                "scaleX": GRID_DEG,
                                "shearX": 0,
                                "translateX": bx[0],
                                "shearY": 0,
                                "scaleY": -GRID_DEG,
                                "translateY": bx[3],
                            },
                            "crsCode": "EPSG:4326",
                        },
                    }
                    arr = np.load(io.BytesIO(ee.data.computePixels(req)), allow_pickle=False)["snow"]
                    out[i : i + h, j : j + w][m] = np.clip(np.round(arr[:h, :w]), 0, 100).astype(np.uint8)[m]
            prof = {
                "driver": "GTiff",
                "dtype": "uint8",
                "count": 1,
                "height": H,
                "width": W,
                "crs": "EPSG:4326",
                "transform": from_origin(x0, y0, GRID_DEG, GRID_DEG),
                "nodata": 255,
                "compress": "deflate",
            }
            with rasterio.open(path, "w", **prof) as dst:
                dst.write(out, 1)
            print(f"  WorldCover {year} snow fraction written", flush=True)
        ref = rasterio.open(path).read(1).astype(float)
        lat = y0 - (np.arange(H) + 0.5) * GRID_DEG
        area = (GRID_DEG * 111.32) ** 2 * np.cos(np.radians(lat))[:, None] * np.ones((1, W))  # km²
        ok = ref <= 100
        rows = [{"map": "WorldCover (10 m, fraction)", "snow_km2": float((ref[ok] / 100 * area[ok]).sum())}]
        mapyear = g["map_year"][year]
        maps = {"official": f"official_LC_Type1_{mapyear}.tif"}
        maps |= {r: f"{r}_LC_Type1_{mapyear}.tif" for r in ("exp007", "exp007vcf", "exp007vcftrees")}
        glacier = ok & (ref >= g["glacier_pct"])
        for name, f in maps.items():
            a = rasterio.open(cfg["out"] / "maps" / f).read(1)
            snow = a == 15
            cls = pd.Series(a[glacier]).value_counts(normalize=True)
            rows.append(
                {
                    "map": f"{name} {mapyear}",
                    "snow_km2": float(area[snow].sum()),
                    f"recall_wc>={g['glacier_pct']}%": float(snow[glacier].mean()),
                    "mean_wc_pct_in_mapped_snow": float(ref[snow & ok].mean())
                    if (snow & ok).any()
                    else np.nan,
                    "glacier_px_as_barren": float(cls.get(16, 0)),
                    "glacier_px_as_other": float(1 - cls.get(15, 0) - cls.get(16, 0)),
                }
            )
        d = pd.DataFrame(rows)
        d.to_csv(cfg["out"] / "compare" / f"glaciers_{year}.csv", index=False)
        print(d.round(3).to_string(index=False))


STEPS = [
    "training_nbar",
    "zone_nbar",
    "features",
    "train",
    "predict",
    "variant",
    "vcf_prior",
    "hmm",
    "official",
    "compare",
    "glaciers",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--years", help="comma-separated years overriding the config (e.g. official maps)")
    ap.add_argument("--run", choices=["noprior", "vcf", "vcftrees"], default="noprior", help="run variant")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.years:
        cfg["years"] = [int(y) for y in args.years.split(",")]
    cfg["run"] = args.run
    cfg["map_prefix"] = "exp007" if args.run == "noprior" else f"exp007{args.run}"
    globals()[f"step_{args.step}"](cfg)


if __name__ == "__main__":
    main()
