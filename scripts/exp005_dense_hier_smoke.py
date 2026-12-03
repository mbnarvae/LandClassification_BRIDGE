"""EXP005: do FROZEN foundation models detect páramo, flooded páramo and wetlands by themselves?

Antisana + Zhurucay, HLS 2023 dry + wet (EXP003 inputs), six frozen encoders (EXP004), no training at all.

Steps (each skips work already on disk; a dropped Colab session resumes where it stopped):
  dense    GPU. Sliding-window tokens every ``stride`` px (16 shifted encoder passes at stride 4), PCA-64 per
           model and layer → <out>/<site>/dense_<model>.npz, timing → <out>/dense_timing.csv
  group    k-means into 64 clusters + Ward tree, per model/layer and for the spectral baseline
           → <out>/groups/<features>.npz, <out>/<site>/groups64_<features>.tif (open in QGIS)
  score    best single group per target ecosystem at every tree level → detectability.csv, summary.csv
  figures  detectability curves, summary heatmap, agreement maps → <out>/figures/

python scripts/exp005_dense_hier_smoke.py all
python scripts/exp005_dense_hier_smoke.py dense --models terramind_v1_small --stride 16     # quick check
python scripts/exp005_dense_hier_smoke.py all --inputs <dir with EXP003 site folders> --out <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from bridge_lc.config import REPO_ROOT, load_yaml

CFG_PATH = REPO_ROOT / "experiments/exp005_ec_sites_dense_hier/experiment.yaml"
P = 16


def _load_exp003():
    spec = importlib.util.spec_from_file_location("exp003", REPO_ROOT / "scripts/exp003_ec_sites_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E3 = _load_exp003()  # label normalisation, rasterisation and palette shared with EXP003/EXP004
FILL = E3.FILL


def load_cfg(inputs: str | None = None, out: str | None = None) -> dict:
    cfg = load_yaml(CFG_PATH)
    merged = load_yaml(cfg["base"]) | cfg
    merged["inputs_dir"] = Path(inputs).expanduser() if inputs else REPO_ROOT / cfg["inputs_dir"]
    merged["output_dir"] = Path(out).expanduser() if out else REPO_ROOT / cfg["output_dir"]
    return merged


def in_dir(cfg: dict, site: dict) -> Path:
    return cfg["inputs_dir"] / site["id"]


def out_dir(cfg: dict, *parts: str) -> Path:
    d = cfg["output_dir"].joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_site(cfg: dict, site: dict):
    """HLS composite as (C, T, H, W) float32, the all-bands-valid mask and the raster profile."""
    import rasterio

    im = cfg["imagery"]
    T, C = len(im["seasons"]), len(im["bands"])
    with rasterio.open(in_dir(cfg, site) / f"hls_{im['year']}.tif") as src:
        img, prof = src.read(), src.profile
    H, W = img.shape[1:]
    x = img.astype(np.float32).reshape(T, C, H, W).transpose(1, 0, 2, 3)
    return x, (img != FILL).all(0), prof


# --------------------------------------------------------------------------- dense
def step_dense(cfg: dict, models: list[str]) -> None:
    import pandas as pd
    import torch

    from bridge_lc.features.dense import PCA, dense_geometry, dense_map, window_valid_frac
    from bridge_lc.models.embeddings import PatchEmbedder

    dn, im = cfg["dense"], cfg["imagery"]
    stride, tile, bs = dn["stride"], dn["tile"], dn["batch_size"]
    dev = pick_device()
    amp = bool(dn["amp"]) and dev == "cuda"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    print(f"device: {gpu}, stride {stride} px ({(P // stride) ** 2} passes), AMP {amp}", flush=True)
    sites = {s["id"]: load_site(cfg, s) for s in cfg["sites"]}
    timing = []
    for name in models:
        todo = [s for s in cfg["sites"] if not (out_dir(cfg, s["id"]) / f"dense_{name}.npz").exists()]
        if not todo:
            print(f"[{name}] dense features exist, skipping", flush=True)
            continue
        t0 = time.time()
        model = PatchEmbedder(name, n_frames=len(im["seasons"]), bands=im["bands"], device=dev)
        print(f"[{name}] loaded in {time.time() - t0:.0f} s, layers {model.layers}", flush=True)

        def embed(xb, model=model):
            outs = model(torch.from_numpy(xb).to(dev), amp=amp)
            return {ly: v.float().cpu().numpy() for ly, v in outs.items()}

        # 1. PCA per layer, fitted on the plain 16-px tokens of all sites (same projection for every site)
        pca_path = out_dir(cfg) / f"pca_{name}.npz"
        if pca_path.exists():
            z = np.load(pca_path)
            pcas = {}
            for ly in model.layers:
                p = PCA(dn["pca_dims"])
                p.mean_, p.components_ = z[f"mean{ly}"], z[f"components{ly}"]
                p.explained_variance_ratio_ = z[f"evr{ly}"]
                pcas[ly] = p
        else:
            t1 = time.time()
            samples = {ly: [] for ly in model.layers}
            for x, valid, _ in sites.values():
                tok = dense_map(embed, model.standardise(x, FILL), stride=P, tile=tile, batch_size=bs)
                ok = window_valid_frac(valid, P) >= dn["min_valid_frac"]
                for ly in model.layers:
                    samples[ly].append(tok[ly][ok])
            pcas = {ly: PCA(dn["pca_dims"]).fit(np.concatenate(v)) for ly, v in samples.items()}
            np.savez(
                pca_path,
                **{f"mean{ly}": p.mean_ for ly, p in pcas.items()},
                **{f"components{ly}": p.components_ for ly, p in pcas.items()},
                **{f"evr{ly}": p.explained_variance_ratio_ for ly, p in pcas.items()},
            )
            evr = {ly: round(float(p.explained_variance_ratio_.sum()), 3) for ly, p in pcas.items()}
            print(f"[{name}] PCA-{dn['pca_dims']} fitted in {time.time() - t1:.0f} s, variance kept {evr}")

        # 2. sliding-window pass per site, projected batch by batch
        for site in todo:
            x, valid, _ = sites[site["id"]]
            H, W = valid.shape
            Hc, Wc, pad0 = dense_geometry(H, W, stride, P)
            t1, last = time.time(), [0.0]

            def progress(done, total, name=name, site=site, t1=t1, last=last):
                if done == total or time.time() - last[0] > 60:
                    last[0] = time.time()
                    print(
                        f"    [{name}] {site['id']}: {done}/{total} tiles, {time.time() - t1:.0f} s",
                        flush=True,
                    )

            feats = dense_map(
                embed,
                model.standardise(x, FILL),
                stride=stride,
                tile=tile,
                batch_size=bs,
                project=lambda ly, f, pcas=pcas: (
                    pcas[ly].transform(f.reshape(-1, f.shape[-1])).reshape(*f.shape[:-1], -1)
                ),
                progress=progress,
            )
            dt = time.time() - t1
            path = out_dir(cfg, site["id"]) / f"dense_{name}.npz"
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(
                tmp,
                stride=stride,
                pad0=pad0,
                H=H,
                W=W,
                **{f"layer{ly}": f.astype(np.float16) for ly, f in feats.items()},
            )
            tmp.rename(path)
            km2 = H * W * 900 / 1e6
            print(
                f"[{name}] {site['id']}: {Hc}×{Wc} cells, {dt:.0f} s ({km2 / dt * 60:.0f} km²/min)",
                flush=True,
            )
            timing.append(
                {
                    "model": name,
                    "site": site["id"],
                    "stride": stride,
                    "km2": round(km2),
                    "seconds": round(dt, 1),
                    "km2_per_min": round(km2 / dt * 60, 1),
                    "device": gpu,
                    "amp": amp,
                    "batch_size": bs,
                }
            )
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    if timing:
        tpath = out_dir(cfg) / "dense_timing.csv"
        new = pd.DataFrame(timing)
        (pd.concat([pd.read_csv(tpath), new]) if tpath.exists() else new).to_csv(tpath, index=False)


# --------------------------------------------------------------------------- group
def target_layers(cfg: dict) -> dict:
    lc_year = cfg["references"]["compare_land_cover_year"]
    return {"ecosystem": ("ecosystems", "label"), "land_cover": (f"land_cover_{lc_year}", "level2")}


def target_match(tcfg: dict, name: str) -> bool:
    return name in tcfg.get("names", []) or any(w in name for w in tcfg.get("contains", []))


def cell_table(cfg: dict):
    """One row per valid dense cell: site, i, j, spectral window features, target / reference fractions."""
    import geopandas as gpd
    import pandas as pd

    from bridge_lc.features.dense import cell_mean, dense_geometry, window_means, window_valid_frac

    stride, im = cfg["dense"]["stride"], cfg["imagery"]
    T, C = len(im["seasons"]), len(im["bands"])
    layers = target_layers(cfg)
    tables = []
    for s in cfg["sites"]:
        x, valid, prof = load_site(cfg, s)
        H, W = valid.shape
        Hc, Wc, _ = dense_geometry(H, W, stride, P)
        df = pd.DataFrame(
            {"site": s["id"], "i": np.repeat(np.arange(Hc), Wc), "j": np.tile(np.arange(Wc), Hc)}
        )
        df["valid_frac"] = window_valid_frac(valid, stride, P).ravel()
        spec = window_means(x.transpose(1, 0, 2, 3).reshape(T * C, H, W), valid, stride, P).reshape(
            Hc * Wc, -1
        )
        for t in range(T):
            red, nir = spec[:, t * C + 2], spec[:, t * C + 3]
            spec = np.column_stack([spec, (nir - red) / (nir + red + 1e-6)])
        df[[f"spec{n}" for n in range(spec.shape[1])]] = spec
        for ref, (layer, col) in layers.items():
            gdf = gpd.read_file(in_dir(cfg, s) / "references.gpkg", layer=layer)
            gdf = gdf[gdf[col].fillna("") != ""]
            any_ref = E3.rasterize(gdf.assign(_one="x"), "_one", (H, W), prof["transform"], {"x": 1})
            df[f"ref_{ref}"] = cell_mean(any_ref > 0, stride).ravel()
            for tname, tcfg in cfg["targets"].items():
                if tcfg["ref"] != ref:
                    continue
                sel = gdf[gdf[col].map(lambda n, tcfg=tcfg: target_match(tcfg, n))]
                m = (
                    E3.rasterize(sel.assign(_one="x"), "_one", (H, W), prof["transform"], {"x": 1})
                    if len(sel)
                    else 0
                )
                df[f"t_{tname}"] = cell_mean(np.asarray(m) > 0, stride).ravel() if len(sel) else 0.0
        tables.append(df)
    df = pd.concat(tables, ignore_index=True).fillna({c: 0.0 for c in (f"t_{t}" for t in cfg["targets"])})
    df = df[df.valid_frac >= cfg["dense"]["min_valid_frac"]]
    df = df[np.isfinite(df.filter(like="spec").to_numpy()).all(1)].reset_index(drop=True)
    return df


def dense_models(cfg: dict) -> list[str]:
    found = None
    for s in cfg["sites"]:
        names = {p.stem[6:] for p in out_dir(cfg, s["id"]).glob("dense_*.npz") if not p.stem.endswith(".tmp")}
        found = names if found is None else found & names
    return [m for m in cfg["models"] if m in found] + sorted(found - set(cfg["models"]))


def feature_sets(cfg: dict, df):
    """Yield (name, model, depth, X) for the spectral baseline and each model layer, rows = ``df`` cells."""
    from sklearn.preprocessing import StandardScaler

    yield (
        "spectral",
        "spectral",
        "baseline",
        StandardScaler().fit_transform(df.filter(like="spec").to_numpy()),
    )
    for m in dense_models(cfg):
        z = {s["id"]: np.load(out_dir(cfg, s["id"]) / f"dense_{m}.npz") for s in cfg["sites"]}
        first = next(iter(z.values()))
        if int(first["stride"]) != cfg["dense"]["stride"]:
            raise ValueError(
                f"{m}: dense features at stride {int(first['stride'])}, config says {cfg['dense']['stride']}"
            )
        lys = sorted(int(k[5:]) for k in first.files if k.startswith("layer"))
        for depth, ly in zip(("mid", "last"), lys, strict=False):
            parts = []
            for s in cfg["sites"]:
                sub = df[df.site == s["id"]]
                parts.append(z[s["id"]][f"layer{ly}"][sub.i.to_numpy(), sub.j.to_numpy()].astype(np.float32))
            yield f"{m}_l{ly}", m, depth, np.concatenate(parts)


def step_group(cfg: dict) -> None:
    import rasterio

    from bridge_lc.evaluation.hierarchy import kmeans, ward_levels
    from bridge_lc.features.dense import dense_geometry, dense_transform

    gp, stride = cfg["grouping"], cfg["dense"]["stride"]
    dev = pick_device()
    dev = "cpu" if dev == "mps" else dev  # float32 index_add on MPS is slower than the CPU here
    df = cell_table(cfg)
    df.to_parquet(out_dir(cfg) / "cells.parquet")
    print(f"{len(df)} valid cells ({df.groupby('site').size().to_dict()}), k-means on {dev}", flush=True)
    meta = {}
    for name, model, depth, X in feature_sets(cfg, df):
        path = out_dir(cfg, "groups") / f"{name}.npz"
        if path.exists():
            print(f"  {name}: groups exist, skipping", flush=True)
            meta[name] = {"model": model, "depth": depth}
            continue
        t0 = time.time()
        labels, centers, inertia = kmeans(X, gp["k_fine"], gp["n_init"], gp["iters"], gp["seed"], dev)
        maps = ward_levels(centers, np.bincount(labels, minlength=gp["k_fine"]))
        np.savez(path, labels=labels.astype(np.int16), maps=maps, centers=centers, inertia=inertia)
        meta[name] = {"model": model, "depth": depth}
        for s in cfg["sites"]:  # fine clusters as GeoTIFF for QGIS (0 … k−1, 255 = no data)
            sel = (df.site == s["id"]).to_numpy()
            with rasterio.open(in_dir(cfg, s) / f"hls_{cfg['imagery']['year']}.tif") as src:
                prof, H, W = src.profile, src.height, src.width
            Hc, Wc, _ = dense_geometry(H, W, stride, P)
            grid = np.full((Hc, Wc), 255, np.uint8)
            grid[df.i[sel], df.j[sel]] = labels[sel]
            p = prof | {
                "count": 1,
                "dtype": "uint8",
                "nodata": 255,
                "height": Hc,
                "width": Wc,
                "transform": dense_transform(prof["transform"], stride),
            }
            p.pop("blockxsize", None), p.pop("blockysize", None)
            p["tiled"] = False
            with rasterio.open(out_dir(cfg, s["id"]) / f"groups{gp['k_fine']}_{name}.tif", "w", **p) as dst:
                dst.write(grid, 1)
        print(f"  {name}: k-means {gp['k_fine']} + Ward tree in {time.time() - t0:.0f} s", flush=True)
    (out_dir(cfg) / "groups" / "features.json").write_text(json.dumps(meta, indent=1))


# --------------------------------------------------------------------------- score
def point_cells(cfg: dict, df):
    """Soil points → (row index in ``df`` or −1, cover label) for every site that has points."""
    import geopandas as gpd
    import rasterio

    stride = cfg["dense"]["stride"]
    key = {(s, i, j): n for n, (s, i, j) in enumerate(zip(df.site, df.i, df.j, strict=True))}
    idx, cover = [], []
    for s in cfg["sites"]:
        try:
            pts = gpd.read_file(in_dir(cfg, s) / "references.gpkg", layer="soil_points")
        except Exception:
            continue
        with rasterio.open(in_dir(cfg, s) / f"hls_{cfg['imagery']['year']}.tif") as src:
            rc = [src.index(x, y) for x, y in zip(pts.geometry.x, pts.geometry.y, strict=True)]
        idx += [key.get((s["id"], r // stride, c // stride), -1) for r, c in rc]
        cover += list(pts["cover"])
    return np.array(idx, np.int64), np.array(cover, object)


def point_labels(tcfg: dict, cover) -> tuple[np.ndarray, np.ndarray]:
    """Positive / negative soil points: negatives are every other cover, or only ``negatives`` if given."""
    pos = np.array([target_match(tcfg, c) for c in cover], bool)
    if "negatives" in tcfg:
        neg = np.array([any(w in c for w in tcfg["negatives"]) for c in cover], bool) & ~pos
    else:
        neg = ~pos
    return pos, neg


def target_sets(cfg: dict, df) -> dict:
    """target → (row indices into df, positive mask, negative mask)."""
    out = {}
    pidx, pcover = point_cells(cfg, df)
    for t, tcfg in cfg["targets"].items():
        if tcfg["ref"] == "soil_points":
            pos, neg = point_labels(tcfg, pcover)
            ok = (pidx >= 0) & (pos | neg)
            out[t] = (pidx[ok], pos[ok], neg[ok])
        else:
            frac, ref = df[f"t_{t}"].to_numpy(), df[f"ref_{tcfg['ref']}"].to_numpy()
            out[t] = (np.arange(len(df)), frac >= 0.5, (frac == 0) & (ref >= 0.5))
    return out


def step_score(cfg: dict) -> None:
    import pandas as pd

    from bridge_lc.evaluation.hierarchy import best_cluster_f1, trivial_f1

    out = out_dir(cfg)
    df = pd.read_parquet(out / "cells.parquet")
    meta = json.loads((out / "groups" / "features.json").read_text())
    tsets = target_sets(cfg, df)
    rows = []
    for name, info in meta.items():
        z = np.load(out / "groups" / f"{name}.npz")
        labels, maps = z["labels"].astype(np.int64), z["maps"]
        for L in range(2, maps.shape[0]):
            g = maps[L][labels]
            share = np.bincount(g, minlength=L) / len(g)
            small = share <= cfg["specific_max_share"]
            for t, (idx, pos, neg) in tsets.items():
                r = best_cluster_f1(g[idx], pos, neg, L)
                rs = best_cluster_f1(g[idx], pos, neg, L, allowed=small)
                rows.append(
                    {
                        "features": name,
                        **info,
                        "level": L,
                        "target": t,
                        **r,
                        "f1_trivial": trivial_f1(r["n_pos"], r["n_neg"]),
                        "area_share": float(share[r["group"]]),
                        "f1_specific": rs["f1"],
                        "precision_specific": rs["precision"],
                        "recall_specific": rs["recall"],
                        "area_share_specific": float(share[rs["group"]]) if rs["group"] >= 0 else 0.0,
                    }
                )
    res = pd.DataFrame(rows)
    thr = cfg["detect_f1"]
    res["detected"] = (res.f1 >= thr) & (res.f1 >= res.f1_trivial + cfg["detect_margin"])
    best = res.loc[res.groupby(["features", "target"]).f1.idxmax()]
    res.to_csv(out / "detectability.csv", index=False)
    first = res[res.detected].groupby(["features", "target"])["level"].min().rename("first_level_detected")
    best = best.drop(columns=[c for c in best.columns if c.endswith("_specific")])
    s = best.merge(first, on=["features", "target"], how="left").rename(
        columns={"level": "best_level", "f1": "best_f1"}
    )
    s["gain_over_trivial"] = s.best_f1 - s.f1_trivial
    spec = res.loc[res.groupby(["features", "target"]).f1_specific.idxmax()]
    spec = spec[["features", "target", "f1_specific", "level", "precision_specific", "area_share_specific"]]
    s = s.merge(spec.rename(columns={"level": "level_specific"}), on=["features", "target"])
    cols = [
        "target",
        "model",
        "depth",
        "features",
        "best_f1",
        "f1_trivial",
        "gain_over_trivial",
        "best_level",
    ]
    cols += ["first_level_detected", "precision", "recall", "area_share", "detected"]
    cols += ["f1_specific", "level_specific", "precision_specific", "area_share_specific", "n_pos", "n_neg"]
    s = s[cols].sort_values(["target", "best_f1"], ascending=[True, False]).round(3)
    s.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 300):
        for t, g in s.groupby("target", sort=False):
            n = g.iloc[0]
            print(f"\n=== {t}  (positives {n.n_pos}, negatives {n.n_neg}, trivial F1 {n.f1_trivial:.2f})")
            print(g.drop(columns=["target", "n_pos", "n_neg", "f1_trivial"]).to_string(index=False))
    print(f"\nOutputs in {out}")


# --------------------------------------------------------------------------- figures
def step_figures(cfg: dict) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import rasterio
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from bridge_lc.features.dense import dense_geometry

    out = out_dir(cfg)
    fdir = out_dir(cfg, "figures")
    PAL, INK, MUTED = E3.PALETTE, E3.INK, E3.MUTED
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
    res = pd.read_csv(out / "detectability.csv")
    summ = pd.read_csv(out / "summary.csv")
    targets = list(cfg["targets"])
    models = [m for m in cfg["models"] if m in set(res.model)]
    color = {m: PAL[i] for i, m in enumerate(models)}  # fixed order = config order
    thr = cfg["detect_f1"]

    # best layer per model and target (mid or last), chosen by best F1 over levels
    def best_features(t):
        s = summ[summ.target == t]
        return {
            m: s[s.model == m].sort_values("best_f1").features.iloc[-1]
            for m in models
            if (s.model == m).any()
        }

    # 1. detectability curves
    ncol = 4
    nrow = int(np.ceil(len(targets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.6 * nrow + 0.9), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, t in zip(axes, targets, strict=False):
        r = res[res.target == t]
        for m, f in best_features(t).items():
            d = r[r.features == f]
            ax.plot(d.level, d.f1, color=color[m], lw=2)
        d = r[r.features == "spectral"]
        ax.plot(d.level, d.f1, color=MUTED, lw=2, ls="--")
        ax.axhline(r.f1_trivial.iloc[0], color=MUTED, lw=1, ls=":")
        ax.axhline(thr, color="#c9c8c3", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
        n = r.iloc[0]
        ax.set_title(f"{t.replace('_', ' ')}  (n+ = {n.n_pos:,})", loc="left", fontsize=10.5)
        ax.grid(axis="y", color="#ecebe8", lw=0.8)
        ax.set_ylim(0, 1)
    for ax in axes[len(targets) :]:
        ax.set_axis_off()
    for ax in axes[-ncol:]:
        ax.set_xlabel("groups in the Ward tree (level)")
    for ax in axes[::ncol]:
        ax.set_ylabel("best single-group F1")
    handles = [Line2D([], [], color=color[m], lw=2, label=m) for m in models]
    handles += [
        Line2D([], [], color=MUTED, lw=2, ls="--", label="spectral baseline"),
        Line2D([], [], color=MUTED, lw=1, ls=":", label="trivial (all cells = target)"),
    ]
    fig.legend(handles=handles, loc="lower left", ncol=5, frameon=False, bbox_to_anchor=(0.01, 0.0))
    fig.suptitle(
        "EXP005 · frozen encoders, sliding-window features, k-means 64 + Ward tree · best layer per model",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(fdir / "detectability_curves.png", dpi=130)
    plt.close(fig)

    # 2. summary heatmap: best F1 per feature set × target (level in small type)
    feats = ["spectral"] + [f for m in models for f in summ[summ.model == m].features.unique()]
    mat = np.full((len(feats), len(targets)), np.nan)
    lev = np.zeros_like(mat)
    for i, f in enumerate(feats):
        for j, t in enumerate(targets):
            row = summ[(summ.features == f) & (summ.target == t)]
            if len(row):
                mat[i, j], lev[i, j] = row.best_f1.iloc[0], row.best_level.iloc[0]
    fig, ax = plt.subplots(figsize=(1.5 * len(targets) + 3, 0.42 * len(feats) + 1.8))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:.2f}\nL{int(lev[i, j])}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if v > 0.6 else INK,
            )
    triv = [res[res.target == t].f1_trivial.iloc[0] for t in targets]
    ax.set_xticks(
        range(len(targets)),
        [f"{t.replace('_', ' ')}\ntrivial {v:.2f}" for t, v in zip(targets, triv, strict=True)],
        rotation=30,
        ha="right",
        fontsize=8.5,
    )
    ax.set_yticks(range(len(feats)), feats, fontsize=8.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Best single-group F1 over tree levels (L = level reached)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(fdir / "summary_heatmap.png", dpi=130)
    plt.close(fig)

    # 3. agreement maps for the wetland / páramo targets
    df = pd.read_parquet(out / "cells.parquet")
    tsets = target_sets(cfg, df)
    stride = cfg["dense"]["stride"]
    pidx, pcover = point_cells(cfg, df)
    agree_cmap = ListedColormap(
        ["#ecebe8", PAL[0], PAL[1], PAL[4]]
    )  # neither, both, group only, reference only
    for t in targets:
        tcfg = cfg["targets"][t]
        bf = {"spectral": "spectral", **best_features(t)}
        for s in cfg["sites"]:
            sel = (df.site == s["id"]).to_numpy()
            if tcfg["ref"] == "soil_points":
                in_site = pidx >= 0
                in_site[in_site] = sel[pidx[in_site]]
                if not in_site.any():
                    continue
            with rasterio.open(in_dir(cfg, s) / f"hls_{cfg['imagery']['year']}.tif") as src:
                H, W = src.height, src.width
            Hc, Wc, _ = dense_geometry(H, W, stride, P)
            panels = []
            for lab, f in bf.items():
                z = np.load(out / "groups" / f"{f}.npz")
                row = summ[(summ.features == f) & (summ.target == t)].iloc[0]
                L = int(row.best_level)
                g = z["maps"][L][z["labels"].astype(np.int64)]
                full = res[(res.features == f) & (res.target == t) & (res.level == L)].iloc[0]
                in_group = g == int(full.group)
                code = np.zeros(len(df))
                if tcfg["ref"] == "soil_points":
                    code[in_group] = 1  # cells of the wetland group
                else:
                    _, pos, _ = tsets[t]
                    code = np.select([in_group & pos, in_group & ~pos, ~in_group & pos], [1, 2, 3], 0)
                grid = np.full((Hc, Wc), np.nan)
                grid[df.i[sel], df.j[sel]] = code[sel]
                panels.append((f"{lab}  ·  F1 {row.best_f1:.2f} at L{L}, {row.area_share:.0%} of area", grid))
            fig, axes = plt.subplots(2, 4, figsize=(19, 9.6))
            extent = None
            if tcfg["ref"] == "soil_points":  # zoom on the points
                ii, jj = df.i.to_numpy()[pidx[in_site]], df.j.to_numpy()[pidx[in_site]]
                pad = max(3, round(3000 / (stride * 30)))  # ≈ 3 km around the points
                extent = (jj.min() - pad, jj.max() + pad, ii.max() + pad, ii.min() - pad)
            for ax in axes.ravel():
                ax.set_axis_off()
            for ax, (title, grid) in zip(axes.ravel(), panels, strict=False):
                ax.imshow(grid, cmap=agree_cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
                if tcfg["ref"] == "soil_points":
                    ppos, pneg = (m[in_site] for m in point_labels(tcfg, pcover))
                    ax.scatter(jj[pneg], ii[pneg], s=9, facecolor="white", edgecolor=INK, lw=0.6)
                    ax.scatter(jj[ppos], ii[ppos], s=9, color=INK)
                    ax.set_xlim(extent[0], extent[1]), ax.set_ylim(extent[2], extent[3])
                ax.set_title(title, loc="left", fontsize=9.5)
            if tcfg["ref"] == "soil_points":
                leg = [
                    Patch(color=PAL[0], label="cells of the best wetland group"),
                    Patch(color="#ecebe8", label="other groups"),
                    Line2D([], [], marker="o", ls="", color=INK, label="soil point: humedal"),
                    Line2D(
                        [],
                        [],
                        marker="o",
                        ls="",
                        mfc="white",
                        mec=INK,
                        label="soil point: " + ", ".join(tcfg.get("negatives", ["other cover"])).lower(),
                    ),
                ]
            else:
                leg = [
                    Patch(color=PAL[0], label="group and MAATE agree"),
                    Patch(color=PAL[1], label="group only"),
                    Patch(color=PAL[4], label="MAATE only"),
                    Patch(color="#ecebe8", label="neither"),
                ]
            fig.legend(handles=leg, loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 0.0))
            fig.suptitle(
                f"{s['name']} · {t.replace('_', ' ')} · best single group per encoder (white = no data)",
                x=0.01,
                ha="left",
                fontsize=12,
            )
            fig.tight_layout(rect=(0, 0.05, 1, 1))
            fig.savefig(fdir / f"{s['id']}_{t}.png", dpi=100)
            plt.close(fig)
    print(f"Figures in {fdir}")


STEPS = ("dense", "group", "score", "figures")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--models", help="comma-separated EMBED_SPECS names (default: config models)")
    ap.add_argument("--inputs", help="folder with the EXP003 site folders (default: data/processed/exp003)")
    ap.add_argument("--out", help="output folder (default: data/processed/exp005)")
    ap.add_argument("--stride", type=int, help="override dense.stride (16 = single pass, quick check)")
    ap.add_argument("--batch-size", type=int, help="override dense.batch_size")
    ap.add_argument("--no-amp", action="store_true", help="float32 on CUDA")
    args = ap.parse_args()
    cfg = load_cfg(args.inputs, args.out)
    if args.stride:
        cfg["dense"]["stride"] = args.stride
    if args.batch_size:
        cfg["dense"]["batch_size"] = args.batch_size
    if args.no_amp:
        cfg["dense"]["amp"] = False
    if args.models:
        cfg["models"] = [m.strip() for m in args.models.split(",") if m.strip()]
    run = {
        "dense": lambda: step_dense(cfg, cfg["models"]),
        "group": lambda: step_group(cfg),
        "score": lambda: step_score(cfg),
        "figures": lambda: step_figures(cfg),
    }
    for step in STEPS:
        if args.step in (step, "all"):
            print(f"=== {step}", flush=True)
            run[step]()


if __name__ == "__main__":
    main()
