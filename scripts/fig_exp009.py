"""EXP009 figures → <out>/figures/.

1. ``maps_<site>.png`` (480 m): HLS false colour, elevation, national ecosystems (grp_eco), national land use
   (grp_lc), IGBP official and rebuilt (run 2 + priors), and k-means clusters of the encoders in
   ``figures.models``, with the local points on top (soil survey ▲, GLanCE ·).
2. ``fine_<site>_s<k>.png`` (120 m, high Andes): HLS false colour, raw national ecosystem label, national
   group, wetland references (bofedal inventory, flooded / wet flag, WorldCover herbaceous wetland),
   WorldCover, atlas clusters (Ward level ``figures.fine_level``) and the `deep` sub-classes, soil points.
3. Charts of the `deep` step: probe accuracy, official-vs-rebuilt adjudication, boundary AUC, soil points.

Clusters are coloured by the national group most of their patches carry (shades separate clusters of the same
group), so a cluster map reads against the national map directly. Usage:
    python scripts/fig_exp009.py [--inputs DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("exp009", HERE / "exp009_fm_patterns.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

GREY = "#d9d9d9"
NODATA = (1, 1, 1, 0)


# --------------------------------------------------------------------------- colour helpers
def hex_rgba(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)) + (1.0,)


def paint(img, rows, cols, colours) -> None:
    """img[rows, cols] = RGBA colours; skipped when the selection is empty (a class absent from a site)."""
    if len(rows):
        img[rows, cols] = np.asarray(list(colours), float).reshape(-1, 4)


def shade(rgba: tuple, k: int, step: float = 0.18) -> tuple:
    """k-th shade of a colour: 0 = itself, then alternately lighter / darker (clusters of the same group)."""
    if k == 0:
        return rgba
    f = min(step * ((k + 1) // 2), 0.85)
    r, g, b, a = rgba
    if k % 2:  # lighter
        return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f, a)
    return (r * (1 - f), g * (1 - f), b * (1 - f), a)


def class_image(grid: np.ndarray, colours: dict) -> np.ndarray:
    """Object grid of class names ('' = no data) → RGBA image."""
    out = np.zeros((*grid.shape, 4))
    out[:] = NODATA
    for k, col in colours.items():
        out[grid == k] = col
    return out


def palette_for(values, palette: dict, fallback: str = GREY) -> dict:
    return {v: hex_rgba(palette.get(str(v), fallback)) for v in values if v not in ("", None)}


def qualitative(values) -> dict:
    """Up to 12 categories: matplotlib tab20 pairs in a fixed order; the rest grey (legend says 'other')."""
    import matplotlib

    tab = matplotlib.colormaps["tab20"].colors
    order = [tab[i] for i in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3)]
    return {v: tuple(order[i]) + (1.0,) if i < len(order) else hex_rgba(GREY) for i, v in enumerate(values)}


def cluster_colours(labels: np.ndarray, groups: np.ndarray, palette: dict) -> dict:
    """Cluster id → colour of its majority national group, shaded per cluster within the group."""
    import pandas as pd

    t = pd.DataFrame({"cl": labels, "g": groups})
    t = t[(t.cl >= 0) & (t.g != "")]
    maj = t.groupby("cl").g.agg(lambda s: s.value_counts().index[0])
    size = t.cl.value_counts()
    out, used = {}, {}
    for cl in size.index:  # biggest cluster of a group gets the pure colour
        g = maj.get(cl, "")
        k = used.get(g, 0)
        used[g] = k + 1
        out[int(cl)] = shade(hex_rgba(palette.get(g, GREY)), k)
    return out


def false_colour(x: np.ndarray, bands: list[str]) -> np.ndarray:
    """(C, H, W) dry-season bands → SWIR1 / NIR / red composite, 2–98 % stretch."""
    rgb = np.stack([x[bands.index(b)] for b in ("SWIR_1", "NIR_NARROW", "RED")], -1).astype(float)
    out = np.zeros_like(rgb)
    for k in range(3):
        v = rgb[..., k]
        lo, hi = np.nanpercentile(v, [2, 98]) if np.isfinite(v).any() else (0, 1)
        out[..., k] = np.clip((v - lo) / (hi - lo + 1e-6), 0, 1)
    a = np.isfinite(rgb).all(-1)
    return np.concatenate([np.nan_to_num(out), a[..., None].astype(float)], -1)


def legend_handles(colours: dict, limit: int = 18):
    from matplotlib.patches import Patch

    items = list(colours.items())[:limit]
    return [Patch(facecolor=c, edgecolor="none", label=str(k).replace("_", " ")) for k, c in items]


# --------------------------------------------------------------------------- layout
def panels(n: int, gh: int, gw: int, strip_ratio: float = 4.0):
    """Figure + axes: stacked strips for long transects, a grid otherwise."""
    import matplotlib.pyplot as plt

    if gw / gh >= strip_ratio:
        h = max(0.9, min(2.2, 16 * gh / gw * 1.6))
        fig, axes = plt.subplots(n, 1, figsize=(16, h * n + 1.2), squeeze=False)
        return fig, axes[:, 0], "strip"
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    w = 4.2
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, w * gh / gw * nrow + 1.4), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n], "grid"


def show(ax, img, title: str, mode: str, **kw):
    ax.imshow(img, interpolation="nearest", aspect="auto" if mode == "strip" else "equal", **kw)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def overlay_points(ax, pts, x0, y1, unit_m, row0=0, col0=0):
    """Soil survey ▲ and GLanCE · in grid units of the panel (pixel centres at integers)."""
    for ds, marker, size, face in (("glance", "o", 2.5, "white"), ("soil", "^", 16, "black")):
        p = pts[pts.dataset == ds]
        if len(p) == 0:
            continue
        px = (p.x - x0) / unit_m - col0 - 0.5
        py = (y1 - p.y) / unit_m - row0 - 0.5
        ax.scatter(px, py, s=size, marker=marker, c=face, edgecolors="black", linewidths=0.4, zorder=3)


# --------------------------------------------------------------------------- 480 m site maps
def site_maps(cfg: dict, fdir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    fc = cfg["figures"]
    pal = fc["palette"]
    igbp = {int(k): v for k, v in fc["igbp_palette"].items()}
    d = pd.read_parquet(cfg["inputs"] / "patches.parquet")
    cl_path = cfg["out"] / "clusters.parquet"
    cl = pd.read_parquet(cl_path) if cl_path.exists() else None
    if cl is not None:  # national group of every clustered patch (all sites: colours are global)
        gg = d.set_index(["site", "r", "c"]).grp_eco.reindex(pd.MultiIndex.from_frame(cl[["site", "r", "c"]]))
        cl_groups = gg.astype(object).where(gg.notna(), "").astype(str).to_numpy()
    pts_path = cfg["inputs"] / "points.parquet"
    pts = pd.read_parquet(pts_path) if pts_path.exists() else None
    s480 = cfg["out"] / "deep" / "subclass_labels_480m.parquet"
    sub480 = pd.read_parquet(s480) if s480.exists() else None
    for site in cfg["sites"]:
        sid = site["id"]
        g = E.load_grid(cfg, sid)
        P = cfg["patch_px"]
        gh, gw = g["H"] // P, g["W"] // P
        s = d[d.site == sid]
        if s.empty:
            continue
        r, c = s.r.to_numpy(), s.c.to_numpy()

        def grid(col, s=s, r=r, c=c, gh=gh, gw=gw):
            a = np.full((gh, gw), "", dtype=object)
            v = s[col].astype(object).where(s[col].notna() & s.in_zone, "").astype(str).to_numpy()
            a[r, c] = np.where(v == "-1", "", v)
            return a

        layers = []
        hls = E.site_in(cfg, sid) / f"hls_{cfg['year']}.tif"
        if hls.exists():
            sp = E.spectral_features(cfg, sid, r, c)  # (n, 14): dry bands, wet bands, NDVI dry / wet
            img = np.full((gh, gw, 6), np.nan)
            img[r, c] = sp[:, :6]
            layers.append(
                (
                    "HLS 2020 dry season (SWIR1 / NIR / red)",
                    false_colour(img.transpose(2, 0, 1), cfg["hls"]["bands"]),
                    None,
                )
            )
        el = np.full((gh, gw), np.nan)
        el[r, c] = np.where(s.in_zone, s.elev, np.nan)
        layers.append(("Elevation (m, ≥ 1500 m zone)", el, "elev"))
        for col, title in (
            ("grp_eco", "National ecosystem map (group)"),
            ("grp_lc", "National land cover (group)"),
        ):
            a = grid(col)
            layers.append((title, class_image(a, palette_for(np.unique(a), pal)), ("pal", col)))
        for col, title in (
            ("igbp_official", "IGBP official MCD12Q1 2020"),
            ("igbp_run2p", "IGBP rebuilt (run 2)"),
        ):
            a = grid(col)
            cols = {v: hex_rgba(igbp.get(int(v), GREY)) for v in np.unique(a) if v not in ("", "-1")}
            layers.append((title, class_image(a, cols), ("igbp", col)))
        if cl is not None:
            here = (cl.site == sid).to_numpy()
            for model in fc["models"]:
                col = sorted(
                    k for k in cl.columns if k.startswith(f"{model}_l") and k.endswith(f"_k{fc['k']}")
                )
                if not col:
                    continue
                lab = cl[col[-1]].to_numpy()
                colours = cluster_colours(lab, cl_groups, pal)
                img = np.zeros((gh, gw, 4))
                img[:] = NODATA
                paint(
                    img,
                    cl.r.to_numpy()[here],
                    cl.c.to_numpy()[here],
                    (colours.get(int(v), hex_rgba(GREY)) for v in lab[here]),
                )
                layers.append((f"{model} · {fc['k']} clusters", img, None))
        if sub480 is not None:
            here = sub480[sub480.site == sid]
            for model in fc["models"]:
                cols = [k for k in sub480.columns if k.startswith("grp_nat|") and f"|{model}" in k]
                if not cols or here.empty:
                    continue
                img = np.zeros((gh, gw, 4))
                img[:] = NODATA
                for col in cols:
                    cls = col.split("|")[1]
                    v = here[col].to_numpy()
                    m = v >= 0
                    paint(
                        img,
                        here.r.to_numpy()[m],
                        here.c.to_numpy()[m],
                        (shade(hex_rgba(pal.get(cls, GREY)), int(x), 0.4) for x in v[m]),
                    )
                layers.append((f"{model} · páramo / puna / wetland sub-classes", img, None))
                break
        fig, axes, mode = panels(len(layers), gh, gw)
        for ax, (title, img, kind) in zip(axes, layers, strict=True):
            if kind == "elev":
                show(ax, img, title, mode, cmap="Greys")
            else:
                show(ax, img, title, mode)
            if pts is not None and kind in (None, ("pal", "grp_eco")):
                here = pts[pts.site == sid]
                if not title.startswith(("HLS", "National ecosystem")):  # GLanCE only where it helps
                    here = here[here.dataset == "soil"]
                overlay_points(ax, here, g["x0"], g["y1"], P * g["res"])
        handles = legend_handles(palette_for(sorted(set(d.grp_eco.dropna()) | set(d.grp_lc.dropna())), pal))
        from matplotlib.lines import Line2D

        handles += [
            Line2D([], [], marker="^", ls="", mfc="black", mec="black", label="soil survey point"),
            Line2D([], [], marker="o", ls="", ms=3, mfc="white", mec="black", label="GLanCE point"),
        ]
        names = {int(k): v for k, v in fc["igbp_names"].items()}
        present = sorted({int(v) for col in ("igbp_official", "igbp_run2p") for v in s[col] if v >= 0})
        ih = legend_handles({f"{v} {names.get(v, '')}": hex_rgba(igbp.get(v, GREY)) for v in present})
        leg = fig.legend(
            handles=handles,
            loc="lower left",
            ncol=4,
            fontsize=6.5,
            frameon=False,
            title="National groups (maps and cluster colours) · points",
            title_fontsize=7,
        )
        fig.add_artist(leg)
        fig.legend(
            handles=ih, loc="lower right", ncol=3, fontsize=6.5, frameon=False, title="IGBP", title_fontsize=7
        )
        fig.suptitle(
            f"EXP009 · {sid} · 480 m patches. Clusters take the colour of the national group most of their"
            " patches carry (shades = separate clusters).\n"
            "White: outside the ≥ 1500 m zone, or no class in that map.",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.11, 1, 0.96), h_pad=2.4)
        fig.savefig(fdir / f"maps_{sid}.png", dpi=fc["dpi"])
        plt.close(fig)
        print(f"  maps_{sid}.png", flush=True)


# --------------------------------------------------------------------------- 120 m maps
def fine_maps(cfg: dict, fdir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    fc = cfg["figures"]
    pal = fc["palette"]
    wcp = fc["worldcover_palette"]
    cells = pd.read_parquet(cfg["inputs"] / "fine" / "cells.parquet")
    pts_path = cfg["inputs"] / "points.parquet"
    pts = pd.read_parquet(pts_path) if pts_path.exists() else None
    adir = cfg["out"] / "atlas"
    aidx = pd.read_parquet(adir / "cells_index.parquet") if (adir / "cells_index.parquet").exists() else None
    if aidx is not None:  # national group of every atlas cell (colours are global across segments)
        key = ["site", "segment", "i", "j"]
        ga = cells.set_index(key).grp_nat.reindex(pd.MultiIndex.from_frame(aidx[key]))
        atlas_groups = ga.astype(object).where(ga.notna(), "").astype(str).to_numpy()
    sub_path = cfg["out"] / "deep" / "subclass_labels_120m.parquet"
    sub = pd.read_parquet(sub_path) if sub_path.exists() else None
    s = cfg["fine"]["stride"]
    q = cfg["patch_px"] // s
    for sid, k in fc["fine_segments"].items():
        g = E.load_grid(cfg, sid)
        if k >= len(g.get("segments", [])):
            continue
        r0, r1, c0, c1 = g["segments"][k]
        Hc, Wc = (r1 - r0) * q, (c1 - c0) * q
        t = cells[(cells.site == sid) & (cells.segment == k)]
        if t.empty:
            continue
        ii, jj = t.i.to_numpy(), t.j.to_numpy()

        def grid(vals, ii=ii, jj=jj, Hc=Hc, Wc=Wc):
            a = np.full((Hc, Wc), "", dtype=object)
            a[ii, jj] = vals
            return a

        layers = []
        hls = E.site_in(cfg, sid) / f"hls_{cfg['year']}.tif"
        if hls.exists():
            P = cfg["patch_px"]
            x = E.read_window(hls, r0 * P, r1 * P, c0 * P, c1 * P).astype(float)[:6]
            x[x == cfg["imagery"]["fill"]] = np.nan
            with np.errstate(all="ignore"):
                x = np.nanmean(x.reshape(6, Hc, s, Wc, s), axis=(2, 4))
            layers.append(("HLS 2020 dry season, 120 m", false_colour(x, cfg["hls"]["bands"])))
        eco = t.eco_label.astype(object).where(t.eco_label.notna(), "").astype(str).to_numpy()
        top = pd.Series(eco[eco != ""]).value_counts().index[:12].tolist()
        eco_c = qualitative(top)
        layers.append(
            (
                "National ecosystem label (12 most common; grey = other)",
                class_image(
                    grid(np.where(np.isin(eco, top), eco, np.where(eco != "", "other", ""))),
                    eco_c | {"other": hex_rgba(GREY)},
                ),
            )
        )
        gn = t.grp_nat.astype(object).where(t.grp_nat.notna(), "").astype(str).to_numpy()
        layers.append(("National group", class_image(grid(gn), palette_for(np.unique(gn), pal))))
        wet = np.full(len(t), "", dtype=object)
        wet[(t.get("wc_herb_wetland", 0) >= 50).to_numpy()] = "WorldCover herbaceous wetland ≥ 50 %"
        wet[t.wet_flag.fillna(False).astype(bool).to_numpy()] = "national wet / flooded class"
        wet[t.bofedal_inv.fillna(False).astype(bool).to_numpy()] = "bofedal inventory (Peru)"
        wet_c = {
            "bofedal inventory (Peru)": hex_rgba("#08519c"),
            "national wet / flooded class": hex_rgba("#4292c6"),
            "WorldCover herbaceous wetland ≥ 50 %": hex_rgba("#9ecae1"),
        }
        layers.append(("Wetland references", class_image(grid(wet), wet_c)))
        wcn = [n for n in cfg["fine"]["worldcover_classes"].values() if f"wc_{n}" in t]
        dom = np.array(wcn, dtype=object)[np.argmax(np.nan_to_num(t[[f"wc_{n}" for n in wcn]].to_numpy()), 1)]
        layers.append(("WorldCover 2020, dominant class", class_image(grid(dom), palette_for(wcn, wcp))))
        if aidx is not None:
            sel = ((aidx.site == sid) & (aidx.segment == k)).to_numpy()
            for model in fc["models"]:
                lab_f = sorted(adir.glob(f"labels_{model}_l*.npy"))
                prof_f = sorted(adir.glob(f"profiles_{model}_l*.csv"))
                if not lab_f or not prof_f:
                    continue
                lab = np.load(lab_f[-1])
                prof = pd.read_csv(prof_f[-1])
                grp = prof.set_index("cluster")[f"group_L{fc['fine_level']}"]
                lv = grp.reindex(lab).to_numpy()
                colours = cluster_colours(lv, atlas_groups, pal)
                img = np.zeros((Hc, Wc, 4))
                img[:] = NODATA
                paint(
                    img,
                    aidx.i.to_numpy()[sel],
                    aidx.j.to_numpy()[sel],
                    (colours.get(int(v), hex_rgba(GREY)) for v in lv[sel]),
                )
                layers.append((f"{model} · atlas, {fc['fine_level']} groups", img))
        if sub is not None:
            ss = sub[(sub.site == sid) & (sub.segment == k)]
            for model in fc["models"]:
                cols = [c for c in sub.columns if c.startswith("grp_nat|") and f"|{model}_l" in c]
                if not cols:
                    continue
                lab = np.full(len(ss), "", dtype=object)
                for col in cols:
                    v = ss[col].to_numpy()
                    cls = col.split("|")[1]
                    lab[v >= 0] = [f"{cls} {int(x) + 1}" for x in v[v >= 0]]
                names = sorted(set(lab) - {""})
                cc = {}
                for cls in sorted({n.rsplit(" ", 1)[0] for n in names}):
                    for kk, n in enumerate([n for n in names if n.rsplit(" ", 1)[0] == cls]):
                        cc[n] = shade(hex_rgba(pal.get(cls, GREY)), kk, 0.4)
                img = np.zeros((Hc, Wc, 4))
                img[:] = NODATA
                paint(img, ss.i.to_numpy(), ss.j.to_numpy(), (cc.get(v, NODATA) for v in lab))
                layers.append((f"{model} · páramo / puna / wetland sub-classes ({len(names)})", img))
                break
        fig, axes, mode = panels(len(layers), Hc, Wc)
        for ax, (title, img) in zip(axes, layers, strict=True):
            show(ax, img, title, mode)
            if pts is not None:
                pm = cfg["patch_px"] * g["res"]
                pp = pts[(pts.site == sid) & (pts.segment == k)]
                pp = pp if title.startswith("HLS") else pp[pp.dataset == "soil"]
                overlay_points(ax, pp, g["x0"] + c0 * pm, g["y1"] - r0 * pm, s * g["res"])
        handles = legend_handles(eco_c, 12) + legend_handles(wet_c) + legend_handles(palette_for(wcn, wcp))
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
        fig.suptitle(
            f"EXP009 · {sid} segment {k} · 120 m cells ≥ {cfg['fine']['cell_min_elevation_m']} m"
            " · ▲ soil survey"
            " (GLanCE · on the first panel). Atlas groups and sub-classes take the colour of their majority"
            " national group.",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.14, 1, 0.96), h_pad=2.4)
        fig.savefig(fdir / f"fine_{sid}_s{k}.png", dpi=fc["dpi"])
        plt.close(fig)
        print(f"  fine_{sid}_s{k}.png", flush=True)


# --------------------------------------------------------------------------- charts of the deep step
def heatmap(ax, tab, title: str, fmt: str = "{:.2f}", vmin=0.0, vmax=1.0, cmap="Blues"):
    v = tab.to_numpy(float)
    ax.imshow(np.ma.masked_invalid(v), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(
        range(tab.shape[1]),
        [str(c).replace("_", " ") for c in tab.columns],
        rotation=35,
        ha="right",
        fontsize=7,
    )
    ax.set_yticks(range(tab.shape[0]), [str(i).replace("_", " ") for i in tab.index], fontsize=7)
    for (i, j), x in np.ndenumerate(v):
        if np.isfinite(x):
            dark = (x - vmin) / (vmax - vmin + 1e-9) > 0.6
            ax.text(
                j, i, fmt.format(x), ha="center", va="center", fontsize=6.5, color="white" if dark else "#222"
            )
    ax.set_title(title, fontsize=9, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def order_features(index) -> list:
    enc = sorted(i for i in index if not str(i).startswith(("baseline", "spectral")))
    return enc + sorted(i for i in index if str(i).startswith(("baseline", "spectral")))


def deep_charts(cfg: dict, fdir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    dd = cfg["out"] / "deep"
    dpi = cfg["figures"]["dpi"]
    if (dd / "probes_480m.csv").exists():
        p = pd.read_csv(dd / "probes_480m.csv")
        tab = p.pivot_table(index="features", columns="target", values="balanced_accuracy")
        tab = tab.loc[order_features(tab.index)]
        fig, ax = plt.subplots(figsize=(1.0 * tab.shape[1] + 3, 0.32 * tab.shape[0] + 1.6))
        heatmap(ax, tab, "Linear probe on frozen features, 480 m: balanced accuracy (10 km spatial blocks)")
        fig.tight_layout()
        fig.savefig(fdir / "deep_probes_480m.png", dpi=dpi)
        plt.close(fig)
    if (dd / "adjudication.csv").exists():
        a = pd.read_csv(dd / "adjudication.csv")
        types = ["all", "grassland_savanna", "forest_nonforest", "other"]
        pairs = list(dict.fromkeys(a.pair))
        feats = order_features(a.features.unique())
        fig, axes = plt.subplots(
            len(pairs),
            len(types),
            figsize=(3.3 * len(types), 0.28 * len(feats) * len(pairs) + 2),
            squeeze=False,
            sharey=True,
        )
        c_off, c_mid, c_reb = "#2166ac", "#d9d9d9", "#b2182b"
        for i, pair in enumerate(pairs):
            for j, ty in enumerate(types):
                ax = axes[i, j]
                t = a[(a.pair == pair) & (a.type == ty)].set_index("features").reindex(feats)
                y = np.arange(len(feats))
                o, n, rb = t.official.fillna(0), t.neither.fillna(0), t.rebuilt.fillna(0)
                ax.barh(y, o, color=c_off, height=0.7, edgecolor="white", linewidth=1)
                ax.barh(y, n, left=o, color=c_mid, height=0.7, edgecolor="white", linewidth=1)
                ax.barh(y, rb, left=o + n, color=c_reb, height=0.7, edgecolor="white", linewidth=1)
                for yy, ns, nd in zip(y, t.n_scored.fillna(0), t.n_disagree.fillna(0), strict=True):
                    ax.text(1.01, yy, f"{int(ns)}/{int(nd)}", va="center", fontsize=6, color="#555")
                ax.set_xlim(0, 1.18)
                ax.set_yticks(y, [f.replace("_", " ") for f in feats], fontsize=7)
                ax.invert_yaxis()
                ax.set_title(f"{pair} · {ty.replace('_', ' ↔ ')}", fontsize=8.5, loc="left")
                ax.tick_params(axis="x", labelsize=7)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
        from matplotlib.patches import Patch

        fig.legend(
            handles=[
                Patch(color=c_off, label="sides with official MCD12Q1"),
                Patch(color=c_mid, label="neither"),
                Patch(color=c_reb, label="sides with the rebuild"),
            ],
            loc="lower center",
            ncol=3,
            fontsize=8,
            frameon=False,
        )
        fig.suptitle(
            "Disagreement patches: probe trained on agreement patches (numbers: scored / disagreeing)",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        fig.savefig(fdir / "deep_adjudication.png", dpi=dpi)
        plt.close(fig)
    if (dd / "boundaries.csv").exists():
        b = pd.read_csv(dd / "boundaries.csv")
        tab = b.pivot_table(index="features", columns="reference", values="auc")
        tab = tab.loc[order_features(tab.index)]
        fig, ax = plt.subplots(figsize=(1.1 * tab.shape[1] + 3, 0.32 * tab.shape[0] + 1.6))
        heatmap(ax, tab, "Feature jumps at map boundaries: AUC (0.5 = unrelated)", vmin=0.5, vmax=1.0)
        fig.tight_layout()
        fig.savefig(fdir / "deep_boundaries.png", dpi=dpi)
        plt.close(fig)
    if (dd / "points_probes.csv").exists() and (dd / "soil_properties.csv").exists():
        pp = pd.read_csv(dd / "points_probes.csv")
        sp = pd.read_csv(dd / "soil_properties.csv")
        if len(pp) and len(sp):
            pp["col"] = pp.scale + " · " + pp.points
            sp["col"] = sp.scale + " · " + sp.property
            t1 = pp.pivot_table(index="features", columns="col", values="balanced_accuracy")
            t2 = sp.pivot_table(index="features", columns="col", values="r2")
            idx = order_features(t1.index.union(t2.index))
            fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(idx) + 1.8))
            heatmap(axes[0], t1.reindex(idx), "Points: balanced accuracy")
            heatmap(
                axes[1],
                t2.reindex(idx).clip(lower=-0.5),
                "Soil properties: R², catchment held out",
                vmin=0.0,
                vmax=0.8,
            )
            fig.tight_layout()
            fig.savefig(fdir / "deep_points.png", dpi=dpi)
            plt.close(fig)
    print("  deep_*.png", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sites", default=None, help="comma-separated site ids for the 480 m maps")
    ap.add_argument("--models", default=None, help="comma-separated encoders shown (default: figures.models)")
    ap.add_argument("--config", default=None, help="experiment file (default: EXP009)")
    a = ap.parse_args()
    cfg = E.load_cfg(a.inputs, a.out, config=a.config)
    if a.models:
        cfg["figures"]["models"] = a.models.split(",")
    if a.sites:
        keep = set(a.sites.split(","))
        cfg["sites"] = [s for s in cfg["sites"] if s["id"] in keep]
        cfg["figures"]["fine_segments"] = {
            k: v for k, v in cfg["figures"]["fine_segments"].items() if k in keep
        }
    fdir = cfg["out"] / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    site_maps(cfg, fdir)
    fine_maps(cfg, fdir)
    deep_charts(cfg, fdir)


if __name__ == "__main__":
    main()
