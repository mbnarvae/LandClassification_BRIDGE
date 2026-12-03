"""EXP007 map figures: official MCD12Q1 vs the rebuilt MODIS C6 hierarchy (IGBP, LC_Type1).

    python scripts/fig_exp007_maps.py              # zone + site figures for the configured year
    python scripts/fig_exp007_maps.py --year 2016  # another year (2016–2020 rebuilt)
    python scripts/fig_exp007_maps.py --export     # also copy to the paper repo (figures/exp007)

Settings: `map_figures` in experiments/exp007_modis_c6_andes/experiment.yaml.
Outputs: data/processed/exp007/figures.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "experiments/exp007_modis_c6_andes/experiment.yaml"
INK, MUTED = "#1f2328", "#59636e"

# Standard MCD12Q1 LC_Type1 colours (as used by the LP DAAC / Earth Engine catalogue).
IGBP = {
    1: ("Evergreen needleleaf forest", "#05450a"),
    2: ("Evergreen broadleaf forest", "#086a10"),
    3: ("Deciduous needleleaf forest", "#54a708"),
    4: ("Deciduous broadleaf forest", "#78d203"),
    5: ("Mixed forest", "#009900"),
    6: ("Closed shrubland", "#c6b044"),
    7: ("Open shrubland", "#dcd159"),
    8: ("Woody savanna", "#dade48"),
    9: ("Savanna", "#fbff13"),
    10: ("Grassland", "#b6ff05"),
    11: ("Permanent wetland", "#27ff87"),
    12: ("Cropland", "#c24f44"),
    13: ("Urban", "#a5a5a5"),
    14: ("Cropland/natural mosaic", "#ff6d4c"),
    15: ("Snow and ice", "#69fff8"),
    16: ("Barren", "#f9ffa4"),
    17: ("Water", "#1c0dff"),
}
FOREST = {1, 2, 3, 4, 5}
OPEN_HERB = {8, 9, 10}  # woody savanna / savanna / grassland: the tree-cover threshold family

# Disagreement classes for the official-vs-rebuild panel
DIFF = {
    0: ("Same class", "#e6e6e6"),
    1: ("Grassland ↔ savanna / woody savanna", "#d97706"),
    2: ("Forest ↔ non-forest", "#7c3aed"),
    3: ("Other change", "#0e7490"),
}


def load_cfg(path: Path | None = None) -> dict:
    with open(path or CFG_PATH) as f:
        cfg = yaml.safe_load(f)
    m = cfg["map_figures"]
    m["maps"] = REPO_ROOT / m["maps_dir"]
    m["official"] = REPO_ROOT / m.get("official_maps_dir", m["maps_dir"])
    m.setdefault("prefix", "fig_exp007_maps")
    m["out"] = REPO_ROOT / m["output_dir"]
    m["out"].mkdir(parents=True, exist_ok=True)
    return m


def block_mode(a: np.ndarray, f: int, nodata: int = 255, ncls: int = 18) -> np.ndarray:
    """Majority class in f×f blocks (ignores nodata; all-nodata blocks stay nodata)."""
    if f == 1:
        return a
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:h, :w].reshape(h // f, f, w // f, f).transpose(0, 2, 1, 3).reshape(h // f, w // f, f * f)
    counts = np.zeros((h // f, w // f, ncls), dtype=np.uint16)
    for c in range(1, ncls):
        counts[..., c] = (b == c).sum(-1)
    out = counts.argmax(-1).astype(np.uint8)
    out[counts.max(-1) == 0] = nodata
    return out


def diff_class(off: np.ndarray, reb: np.ndarray, nodata: int = 255) -> np.ndarray:
    """Disagreement class per pixel.

    0 same, 1 within grassland / savanna / woody savanna, 2 forest ↔ non-forest, 3 other; 255 nodata.
    """
    out = np.full(off.shape, 3, dtype=np.uint8)
    out[off == reb] = 0
    herb = np.isin(off, list(OPEN_HERB)) & np.isin(reb, list(OPEN_HERB)) & (off != reb)
    out[herb] = 1
    out[np.isin(off, list(FOREST)) != np.isin(reb, list(FOREST))] = 2
    out[(off == nodata) | (reb == nodata) | (off == 0) | (reb == 0)] = nodata
    return out


def read(path: Path, window=None):
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(path) as r:
        win = None if window is None else from_bounds(*window, r.transform).round_offsets().round_lengths()
        a = r.read(1, window=win)
        tr = r.transform if win is None else r.window_transform(win)
    ext = (tr.c, tr.c + tr.a * a.shape[1], tr.f + tr.e * a.shape[0], tr.f)
    return a, ext


def cmap(table: dict):
    from matplotlib.colors import BoundaryNorm, ListedColormap

    keys = sorted(table)
    lut = ["#ffffff"] * 256
    for k in keys:
        lut[k] = table[k][1]
    cm = ListedColormap(lut)
    cm.set_bad("white")
    return cm, BoundaryNorm(np.arange(-0.5, 256.5), 256)


def show(ax, a, ext, table):
    cm, norm = cmap(table)
    ax.imshow(np.ma.masked_equal(a, 255), extent=ext, cmap=cm, norm=norm, interpolation="nearest")


def borders(ax, cfg, ext):
    import geopandas as gpd

    g = gpd.read_file(Path(cfg["countries"]).expanduser())
    g = g.cx[ext[0] - 1 : ext[1] + 1, ext[2] - 1 : ext[3] + 1]
    g.boundary.plot(ax=ax, color="#333333", lw=0.35)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("")
    ax.set_ylabel("")


def legend(fig, present, y, table=IGBP, ncol=4):
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=table[k][1], edgecolor="#999999", lw=0.3, label=table[k][0]) for k in present]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=6.5,
        handlelength=1.2,
        columnspacing=1.0,
    )


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )
    return plt


def paths(cfg, year):
    """Panel title → map path. ``runs`` values: a title (map ``<maps_dir>/<key>_LC_Type1_<year>.tif``) or
    {title, path} with ``path`` a repo-relative template containing {year} (maps of other runs)."""
    out = {"Official MCD12Q1": cfg["official"] / f"official_LC_Type1_{year}.tif"}
    for run, v in cfg["runs"].items():
        if isinstance(v, dict):
            out[v["title"]] = REPO_ROOT / v["path"].format(year=year)
        else:
            out[v] = cfg["maps"] / f"{run}_LC_Type1_{year}.tif"
    return out


def title(cfg, run: str) -> str:
    v = cfg["runs"][run]
    return v["title"] if isinstance(v, dict) else v


def fig_zone(cfg: dict, year: int):
    plt = style()
    srcs = paths(cfg, year)
    f = cfg["zone_downsample"]
    arrs = {}
    for k, p in srcs.items():
        a, ext = read(p)
        arrs[k] = block_mode(a, f)
    off = arrs["Official MCD12Q1"]
    ref_run = title(cfg, cfg["diff_run"])
    d = diff_class(off, arrs[ref_run])
    n = len(arrs) + 1
    fig, axs = plt.subplots(1, n, figsize=(7.4, 3.5), sharey=True, gridspec_kw={"wspace": 0.05})
    fig.subplots_adjust(top=0.9, bottom=0.06, left=0.06, right=0.99)
    present = set()
    for ax, (k, a) in zip(axs, arrs.items(), strict=False):
        show(ax, a, ext, IGBP)
        present |= set(np.unique(a)) - {0, 255}
        ax.set_title(k, fontsize=7.2, color=INK)
    show(axs[-1], d, ext, DIFF)
    valid = d != 255
    share = {c: float((d[valid] == c).mean()) for c in DIFF}
    axs[-1].set_title(cfg.get("diff_title", "Official vs no prior"), fontsize=7.2, color=INK)
    for ax in axs:
        borders(ax, cfg, ext)
        ax.tick_params(labelsize=6)
        ax.set_xticks([-80, -75, -70])
    axs[0].set_ylabel("Latitude (°)")
    from matplotlib.patches import Rectangle

    for s in cfg["sites"].values():  # test-site rectangles (zoomed in the site figure)
        b = s["bbox"]
        axs[0].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#d00000", lw=0.8))
    fig.suptitle(
        f"IGBP land cover {year}, Andes ≥ 1500 m (1/240° grid; majority of {f}×{f} pixels shown; "
        "red boxes: test sites)",
        fontsize=8,
        color=INK,
        y=0.985,
    )
    legend(fig, sorted(int(c) for c in present), 0.0, ncol=6)
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(facecolor=DIFF[c][1], label=f"{DIFF[c][0]} ({share[c]:.0%})") for c in DIFF],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        handlelength=1.2,
        title="Last panel: official vs rebuild (share of mapped pixels)",
        title_fontsize=6.5,
    )
    return fig, share


def fig_sites(cfg: dict, year: int):
    plt = style()
    srcs = paths(cfg, year)
    sites = cfg["sites"]
    fig, axs = plt.subplots(
        len(sites),
        len(srcs),
        figsize=(7.4, 1.45 * len(sites) + 0.4),
        gridspec_kw={"wspace": 0.04, "hspace": 0.08},
    )
    fig.subplots_adjust(top=0.86, bottom=0.04, left=0.04, right=0.99)
    present = set()
    for i, (_sid, s) in enumerate(sites.items()):
        for j, (k, p) in enumerate(srcs.items()):
            ax = axs[i, j]
            a, ext = read(p, window=s["bbox"])
            show(ax, a, ext, IGBP)
            present |= set(np.unique(a)) - {0, 255}
            dem, dext = read(REPO_ROOT / cfg["dem"], window=s["bbox"])
            x = np.linspace(dext[0], dext[1], dem.shape[1])
            y = np.linspace(dext[3], dext[2], dem.shape[0])
            cs = ax.contour(
                x,
                y,
                np.where(dem > -100, dem, np.nan),
                levels=cfg["contours_m"],
                colors="#333333",
                linewidths=0.4,
            )
            if j == 0:
                ax.clabel(cs, fontsize=4.5, fmt="%d")
                ax.set_ylabel(s["name"], fontsize=7.5, color=INK)
            if i == 0:
                ax.set_title(k, fontsize=7.2, color=INK)
            ax.set_xlim(s["bbox"][0], s["bbox"][2])
            ax.set_ylim(s["bbox"][1], s["bbox"][3])
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        f"IGBP {year} at the test sites (full 1/240° resolution; contours "
        f"{', '.join(str(c) for c in cfg['contours_m'])} m; white = below 1500 m or no data)",
        fontsize=8,
        color=INK,
        y=0.985,
    )
    legend(fig, sorted(int(c) for c in present), 0.02, ncol=5)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--config", type=Path, default=None, help="experiment yaml with a map_figures section")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    year = args.year or cfg["year"]
    out = []
    fig, share = fig_zone(cfg, year)
    out.append(f"{cfg['prefix']}_zone_{year}")
    fig.savefig(cfg["out"] / f"{out[-1]}.png", dpi=300)
    fig.savefig(cfg["out"] / f"{out[-1]}.pdf", dpi=300)
    print("disagreement shares (display grid):", {DIFF[k][0]: round(v, 3) for k, v in share.items()})
    fig = fig_sites(cfg, year)
    out.append(f"{cfg['prefix']}_sites_{year}")
    fig.savefig(cfg["out"] / f"{out[-1]}.png", dpi=300)
    fig.savefig(cfg["out"] / f"{out[-1]}.pdf", dpi=300)
    print("wrote", out)
    if args.export:
        dst = Path(cfg["paper_repo"]).expanduser() / "figures" / "exp007"
        dst.mkdir(parents=True, exist_ok=True)
        for name in out:
            for ext in ("png", "pdf"):
                shutil.copy2(cfg["out"] / f"{name}.{ext}", dst)
        print("copied to", dst)


if __name__ == "__main__":
    main()
