"""Conceptual Noah-MP column figures for the paper: páramo / humid puna and montane cloud forest.

Each figure has two columns drawn on the same axes: (a) the Noah-MP default the ecosystem receives today
(MODIS class + STATSGO Loam, 4 layers to 2 m) and (b) the ecosystem as described by the curated literature
table.
Heights, depths and volume fractions are to scale; plant and cloud shapes are schematic.

    python scripts/fig_noahmp_concepts.py            # build figures + values table
    python scripts/fig_noahmp_concepts.py --export   # also copy to the paper repo (figures/concepts)
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "configs/figures/noahmp_concepts.yaml"

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
C_BOUND, C_AVAIL, C_DRAIN = "#1f4e79", "#4a90c2", "#b9d9f2"  # water below WP / WP–FC / FC–saturation
C_MINERAL, C_ORGANIC, C_ROCK = "#d8c6a3", "#7a5c43", "#b8b8b8"
C_LEAF, C_LEAF2, C_STEM = "#5b8c3a", "#8fb569", "#6d5a44"
C_CLOUD, C_FLUX, C_MISSING = "#9aa4ad", "#2b6cb0", "#c2410c"


# ---------------------------------------------------------------- data
def load_cfg() -> dict:
    with open(CFG_PATH) as f:
        cfg = yaml.safe_load(f)
    cfg["out"] = REPO_ROOT / cfg["output_dir"]
    cfg["out"].mkdir(parents=True, exist_ok=True)
    return cfg


def nmp_module(cfg: dict):
    path = Path(cfg["inputs"]["nmp_static_module"]).expanduser()
    spec = importlib.util.spec_from_file_location("nmp_static", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nmp_static"] = mod
    spec.loader.exec_module(mod)
    return mod


def lit_stat(df: pd.DataFrame, variable: str) -> dict | None:
    """Median, interquartile range and n of one literature variable.

    Rows given only as a range use its midpoint."""
    d = df[df.variable == variable]
    v = pd.to_numeric(d.value, errors="coerce")
    lo, hi = pd.to_numeric(d.value_min, errors="coerce"), pd.to_numeric(d.value_max, errors="coerce")
    v = v.fillna((lo + hi) / 2).dropna()
    if v.empty:
        return None
    return {
        "median": float(v.median()),
        "q25": float(v.quantile(0.25)),
        "q75": float(v.quantile(0.75)),
        "min": float(np.nanmin(np.r_[v, lo.dropna()])),
        "max": float(np.nanmax(np.r_[v, hi.dropna()])),
        "n": int(len(v)),
    }


def literature(cfg: dict) -> dict[str, dict]:
    lit = pd.read_csv(Path(cfg["inputs"]["literature"]).expanduser())
    veg = pd.read_csv(Path(cfg["inputs"]["vegetation"]).expanduser())
    lit = lit.merge(veg[["site_id", "ecosystem_class"]], on="site_id", how="left")
    out = {}
    for key, col in cfg["columns"].items():
        d = lit[lit.ecosystem_class == col["ecosystem_class"]]
        if col.get("exclude_units"):
            d = d[~d.vegetation_unit.fillna("").str.contains(col["exclude_units"], case=False, regex=True)]
        out[key] = {v: lit_stat(d, v) for v in sorted(d.variable.unique())}
        out[key]["_sites"] = int(d.site_id.nunique())
    return out


def defaults(cfg: dict, nmp) -> dict[str, dict]:
    veg = nmp.veg_params("MODIS")
    soil = nmp.soil_params()
    si = nmp.SOIL_NAMES.index(cfg["noahmp"]["default_soil"])
    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    layers = np.cumsum(cfg["noahmp"]["soil_layers_m"])
    out = {}
    for key, col in cfg["columns"].items():
        i = nmp.MODIS_NAMES.index(col["default_veg"])
        lai = float(np.mean([veg[f"LAI_{m}"][i] for m in months]))
        sai = float(np.mean([veg[f"SAI_{m}"][i] for m in months]))
        nroot = int(veg["NROOT"][i])
        out[key] = {
            "veg_class": col["default_veg"],
            "hvt": veg["HVT"][i],
            "hvb": veg["HVB"][i],
            "lai_mean": lai,
            "lai_jan": veg["LAI_JAN"][i],
            "lai_jul": veg["LAI_JUL"][i],
            "sai_mean": sai,
            "ch2op": veg["CH2OP"][i],
            "canopy_storage_mm": veg["CH2OP"][i] * (lai + sai),
            "root_depth_m": float(layers[nroot - 1]) if nroot > 0 else 0.0,
            "soil_class": cfg["noahmp"]["default_soil"],
            "smcmax": soil["MAXSMC"][si],
            "smcref": soil["REFSMC"][si],
            "smcwlt": soil["WLTSMC"][si],
            "organic_same_as_loam": all(
                soil[p][si] == soil[p][nmp.SOIL_NAMES.index("Organic material")]
                for p in ("MAXSMC", "REFSMC", "WLTSMC")
            ),
            "layers_m": cfg["noahmp"]["soil_layers_m"],
        }
    return out


def values_table(lit: dict, dft: dict) -> pd.DataFrame:
    rows = []
    pairs = [
        ("canopy_height", "hvt", "Canopy height (m)"),
        ("LAI", "lai_mean", "LAI (default: annual mean of monthly table)"),
        ("canopy_storage_capacity", "canopy_storage_mm", "Canopy water storage (mm)"),
        ("rooting_depth", "root_depth_m", "Rooting depth (m)"),
        ("soil_depth", None, "Soil depth (m); default column 2 m"),
        ("organic_layer_thickness", None, "Organic layer (m)"),
        ("porosity_theta_s", "smcmax", "Porosity θs → SMCMAX"),
        ("field_capacity", "smcref", "Field capacity → SMCREF"),
        ("wilting_point", "smcwlt", "Wilting point → SMCWLT"),
        ("ET", None, "ET (mm/yr)"),
        ("interception_loss", None, "Interception loss (mm/yr)"),
    ]
    for key in lit:
        for var, dkey, label in pairs:
            s = lit[key].get(var)
            rows.append(
                {
                    "column": key,
                    "variable": label,
                    "noahmp_default": round(dft[key][dkey], 3)
                    if dkey
                    else (2.0 if var == "soil_depth" else None),
                    "lit_median": None if s is None else round(s["median"], 3),
                    "lit_q25": None if s is None else round(s["q25"], 3),
                    "lit_q75": None if s is None else round(s["q75"], 3),
                    "lit_n": 0 if s is None else s["n"],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- drawing primitives
def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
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


XMAX = 2.0  # axes x-range: column drawn on 0–1, notes on 1.05–2.0


def tussock(ax, x, h, w, rng, color=C_LEAF):
    """A bunch grass: arched blades from one base."""
    for k in range(16):
        ang = rng.uniform(-1.0, 1.0)
        hh = h * rng.uniform(0.6, 1.0)
        t = np.linspace(0, 1, 20)
        xs = x + ang * w * t**1.6
        ys = hh * np.sin(t * np.pi / 2) - 0.15 * hh * (abs(ang) * t) ** 3
        ax.plot(xs, ys, color=color if k % 3 else C_LEAF2, lw=0.8, solid_capstyle="round", zorder=3)


def rosette(ax, x, h, w, color="#9fb98a"):
    """Giant stem rosette: thick trunk of dead leaves and a dense crown of upright woolly leaves."""
    ax.fill_between([x - 0.018, x + 0.018], 0, h * 0.8, color="#a39276", zorder=3, lw=0)
    for a in np.linspace(0.35, np.pi - 0.35, 13):
        ax.plot(
            [x, x + w * np.cos(a)],
            [h * 0.78, h * 0.78 + 0.22 * h * np.sin(a)],
            color=color,
            lw=2.0,
            solid_capstyle="round",
            zorder=4,
        )


def cushion(ax, x, w, h, color="#6f9e4a"):
    t = np.linspace(0, np.pi, 30)
    ax.fill(x + w / 2 * np.cos(t), h * np.sin(t), color=color, lw=0, zorder=3)


def _ellipse(xy, w, h, color, alpha=1.0, z=3):
    from matplotlib.patches import Ellipse

    return Ellipse(xy, w, h, facecolor=color, edgecolor="none", alpha=alpha, zorder=z)


def tree(ax, x, h, rng, ymax, epiphytes=False):
    """Trunk plus a crown of overlapping ellipses; crown size grows with height. Epiphyte mats on the trunk
    and branches, hanging moss / lichen strands from the crown."""
    crown_h = 0.26 * h
    crown_w = 0.14 + 0.009 * h
    base = h - crown_h
    ax.plot(
        [x, x], [0, base + crown_h * 0.3], color=C_STEM, lw=1.2 + 0.06 * h, zorder=3, solid_capstyle="butt"
    )
    for _ in range(6):
        cx = x + rng.uniform(-0.3, 0.3) * crown_w
        cy = base + crown_h * rng.uniform(0.35, 0.65)
        ax.add_patch(
            _ellipse(
                (cx, cy),
                crown_w * rng.uniform(0.55, 0.8),
                crown_h * rng.uniform(0.45, 0.65),
                C_LEAF if rng.random() > 0.4 else C_LEAF2,
            )
        )
    if epiphytes:
        for y in np.linspace(0.2, 0.9, 4) * base:  # moss / bromeliad mats on alternating sides
            side = 1 if rng.random() > 0.5 else -1
            ax.add_patch(_ellipse((x + side * 0.014, y), 0.03, ymax * 0.016, "#3f7d3a", z=4))
        for _ in range(7):
            hx = x + rng.uniform(-0.4, 0.4) * crown_w
            hy = base + crown_h * rng.uniform(0.1, 0.3)
            ax.plot([hx, hx], [hy, hy - ymax * rng.uniform(0.02, 0.05)], color="#7fa36b", lw=0.7, zorder=4)


def cloud(ax, x0, x1, y0, y1, rng, alpha=0.32):
    for _ in range(30):
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        ax.add_patch(
            _ellipse(
                (cx, cy),
                rng.uniform(0.12, 0.28),
                (y1 - y0) * rng.uniform(0.3, 0.6),
                C_CLOUD,
                alpha=alpha,
                z=5,
            )
        )


def arrow(ax, xy0, xy1, color=C_FLUX, lw=1.3, style="-|>", ls="-", z=6):
    ax.annotate(
        "",
        xy=xy1,
        xytext=xy0,
        zorder=z,
        arrowprops={
            "arrowstyle": style,
            "color": color,
            "lw": lw,
            "linestyle": ls,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
    )


def note(ax, x, y, text, color=INK, size=6.6, **kw):
    ax.text(x, y, text, color=color, fontsize=size, va="top", ha="left", zorder=7, linespacing=1.3, **kw)


def soil_layer(ax, top, bot, wp, fc, sat, solid=C_MINERAL, wp_known=True):
    """Volumetric partition of one layer along x (0–1 = volume fraction)."""
    h = bot - top
    if wp_known:
        ax.barh(top, wp, height=h, align="edge", color=C_BOUND, lw=0, zorder=2)
        ax.barh(top, fc - wp, left=wp, height=h, align="edge", color=C_AVAIL, lw=0, zorder=2)
    else:
        ax.barh(
            top, fc, height=h, align="edge", color=C_AVAIL, lw=0, zorder=2, hatch="////", edgecolor=C_BOUND
        )
    ax.barh(top, sat - fc, left=fc, height=h, align="edge", color=C_DRAIN, lw=0, zorder=2)
    ax.barh(top, 1 - sat, left=sat, height=h, align="edge", color=solid, lw=0, zorder=2)
    ax.plot([0, 1], [bot, bot], color="white", lw=0.8, zorder=3)


def setup_axes(top, bot, ymax, depth_max, show_y: bool):
    for ax in (top, bot):
        ax.set_xlim(0, XMAX)
        ax.spines["bottom"].set_bounds(0, 1)
    top.set_ylim(0, ymax * 1.06)
    top.spines["bottom"].set_visible(False)
    top.set_xticks([])
    top.spines["left"].set_bounds(0, ymax)
    bot.set_ylim(depth_max, 0)
    bot.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    bot.set_xlabel("Volume fraction (m³ m⁻³)", x=0.5 / XMAX, labelpad=2)
    bot.spines["left"].set_bounds(depth_max, 0)
    top.plot([0, 1], [0, 0], color=C_STEM, lw=1.2, zorder=4)
    if show_y:
        top.set_ylabel("Height above ground (m)")
        bot.set_ylabel("Depth (m)")


def bottom_line(bot):
    bot.plot([0, 1], [2.0, 2.0], color=INK, lw=0.8, ls=(0, (4, 3)), zorder=4)
    bot.text(1.03, 2.0, "Noah-MP\ncolumn\nbottom", fontsize=6, color=INK, va="center", zorder=4)


# ---------------------------------------------------------------- figures
def fmt(s: dict | None, unit: str = "", nd: int = 2) -> str:
    """Median (IQR; n) — the caption explains the brackets."""
    if s is None:
        return "n/a"
    if s["n"] < 3:
        return f"{s['median']:.{nd}f}{unit} (n={s['n']})"
    return f"{s['median']:.{nd}f}{unit} ({s['q25']:.{nd}f}–{s['q75']:.{nd}f}; n={s['n']})"


def legend_soil(fig, y):
    from matplotlib.patches import Patch

    handles = [
        Patch(color=C_BOUND, label="Water below wilting point"),
        Patch(color=C_AVAIL, label="Plant-available water (WP–FC)"),
        Patch(color=C_DRAIN, label="Drains by gravity (FC–saturation)"),
        Patch(color=C_MINERAL, label="Mineral solids"),
        Patch(color=C_ORGANIC, label="Organic / andic solids"),
        Patch(facecolor=C_ROCK, hatch="xx", edgecolor="#8a8a8a", label="Bedrock / consolidated ash"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=3,
        frameon=False,
        fontsize=6.8,
        handlelength=1.4,
        columnspacing=1.2,
    )


def title(ax, letter: str, head: str, sub: str):
    ax.set_title(f"({letter}) {head}", loc="left", fontsize=8.5, color=INK, fontweight="bold", pad=14)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")


def default_column(top, bot, d: dict, ymax: float, forest: bool):
    """Noah-MP default: one big-leaf canopy between HVB and HVT, 4 layers of one soil texture to 2 m."""
    from matplotlib.patches import FancyBboxPatch

    top.add_patch(
        FancyBboxPatch(
            (0.08, d["hvb"]),
            0.84,
            d["hvt"] - d["hvb"],
            boxstyle="round,pad=0,rounding_size=0.04",
            facecolor=C_LEAF2,
            edgecolor=C_LEAF,
            alpha=0.55,
            lw=1,
            zorder=2,
            mutation_aspect=ymax / XMAX,
        )
    )
    if forest:
        for x in (0.25, 0.5, 0.75):
            top.plot([x, x], [0, d["hvb"]], color=C_STEM, lw=2.2, zorder=3)
    top.text(
        0.5,
        (d["hvt"] + d["hvb"]) / 2,
        "one big-leaf\ncanopy",
        ha="center",
        va="center",
        fontsize=7,
        color=INK,
        zorder=4,
    )
    for x in np.linspace(0.15, 0.85, 6):
        arrow(top, (x, ymax), (x, ymax * 0.86), lw=0.9)
    top.text(0.5, ymax * 1.01, "rain / snow", ha="center", va="bottom", fontsize=6.8, color=C_FLUX)
    lai = (
        f"LAI {d['lai_jan']:g} (Jan) – {d['lai_jul']:g} (Jul):\n northern-hemisphere cycle"
        if d["lai_jan"] != d["lai_jul"]
        else f"LAI {d['lai_jul']:g} all year"
    )
    note(
        top,
        1.05,
        ymax,
        f"HVT {d['hvt']:g} m, HVB {d['hvb']:g} m\n{lai}\n"
        f"canopy storage\n CH2OP×(LAI+SAI) = {d['canopy_storage_mm']:.2f} mm\n"
        f"roots to {d['root_depth_m']:g} m\n"
        f"rain only: no fog input",
    )
    depth = 0.0
    for dz in d["layers_m"]:
        soil_layer(bot, depth, depth + dz, d["smcwlt"], d["smcref"], d["smcmax"])
        depth += dz
    if d["root_depth_m"] < depth:
        bot.plot([0, 1], [d["root_depth_m"]] * 2, color="white", lw=1.0, ls=(0, (2, 2)), zorder=4)
        bot.text(
            0.98,
            d["root_depth_m"] - 0.03,
            "roots",
            ha="right",
            va="bottom",
            fontsize=6.3,
            color="white",
            zorder=4,
        )
    arrow(bot, (0.6, depth - 0.25), (0.6, depth + 0.25), color=C_FLUX)
    bot.text(0.63, depth + 0.13, "free drainage", fontsize=6.3, color=C_FLUX, va="center")
    fc_mm = 1000 * d["smcref"] * depth
    note(
        bot,
        1.05,
        0.03,
        f"STATSGO {d['soil_class']}, all layers\n"
        f"SMCMAX {d['smcmax']:.3f}\nSMCREF {d['smcref']:.3f}\nSMCWLT {d['smcwlt']:.3f}\n"
        f"layers {' / '.join(f'{z:g}' for z in d['layers_m'])} m\n"
        f"water at FC: {fc_mm:.0f} mm in {depth:g} m"
        + ("\n\n'Organic material' class\n has the same values" if d["organic_same_as_loam"] else ""),
    )


def new_figure(plt, height_ratios):
    fig, axs = plt.subplots(
        2, 2, figsize=(7.4, 6.6), gridspec_kw={"height_ratios": height_ratios, "hspace": 0.12, "wspace": 0.08}
    )
    return fig, axs


def fig_paramo(cfg: dict, lit: dict, dft: dict):
    plt = style()
    L, D, col = lit["paramo"], dft["paramo"], cfg["columns"]["paramo"]
    ymax, depth_max = col["ymax_m"], 2.4
    fig, axs = new_figure(plt, [1, 1.2])
    for j in range(2):
        setup_axes(axs[0, j], axs[1, j], ymax, depth_max, j == 0)
    rng = np.random.default_rng(3)

    default_column(axs[0, 0], axs[1, 0], D, ymax, forest=False)
    title(axs[0, 0], "a", "Noah-MP default", f"MODIS {D['veg_class']} on STATSGO {D['soil_class']}")

    top, bot = axs[0, 1], axs[1, 1]
    h = L["canopy_height"]["median"]
    for x in (0.12, 0.34, 0.66, 0.88):
        tussock(top, x, h * rng.uniform(0.85, 1.15), 0.08, rng)
    rosette(top, 0.5, 1.5, 0.09)
    cushion(top, 0.76, 0.1, 0.1)
    cushion(top, 0.22, 0.07, 0.07)
    for x in np.linspace(0.1, 0.9, 9):
        arrow(top, (x, ymax), (x, ymax * 0.9), lw=0.6)
    top.text(
        0.5,
        ymax * 1.01,
        "frequent drizzle, low-intensity rain",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=C_FLUX,
    )
    for y in (1.6, 2.1):  # fog / wind-driven drizzle onto the vegetation
        arrow(top, (0.0, y), (0.22, y - 0.25), color="#4b5563", lw=1.0, ls=(0, (3, 2)))
    top.text(0.0, 2.25, "fog", fontsize=6.5, color="#4b5563", va="bottom")
    arrow(top, (0.95, 0.9), (0.95, 1.9), color="#0f766e", lw=1.1)
    top.text(0.93, 1.95, "low ET", ha="right", va="bottom", fontsize=6.5, color="#0f766e")
    top.text(0.5, 1.5 * 1.02, "rosette", ha="center", va="bottom", fontsize=6, color=MUTED)
    top.text(0.76, 0.13, "cushion", ha="center", va="bottom", fontsize=6, color=MUTED)
    et = L["ET"]
    note(
        top,
        1.05,
        ymax,
        f"tussock grasses, rosettes, cushions\n"
        f"height {fmt(L['canopy_height'], ' m', 1)}\n"
        f"LAI {fmt(L['LAI'], '', 1)}\n"
        f"canopy storage\n {fmt(L['canopy_storage_capacity'], ' mm', 1)}\n"
        f"roots {fmt(L['rooting_depth'], ' m')}\n"
        f"ET {et['median']:.0f} mm/yr (n={et['n']})",
    )
    title(top, "b", col["title"], f"literature, {L['_sites']} sites (puna: 1 value in the table)")

    sd = L["soil_depth"]["median"]
    wp, fc, sat = (L[v]["median"] for v in ("wilting_point", "field_capacity", "porosity_theta_s"))
    soil_layer(bot, 0, sd, wp, fc, sat, solid=C_ORGANIC)
    bot.barh(
        sd,
        1,
        height=depth_max - sd,
        align="edge",
        color=C_ROCK,
        hatch="xx",
        edgecolor="#8a8a8a",
        lw=0,
        zorder=1,
    )
    bottom_line(bot)
    rd = L["rooting_depth"]["median"]
    bot.plot([0, 1], [rd, rd], color="white", lw=1.0, ls=(0, (2, 2)), zorder=4)
    bot.text(0.98, rd - 0.03, "roots", ha="right", va="bottom", fontsize=6.3, color="white", zorder=4)
    arrow(bot, (0.05, sd - 0.06), (0.97, sd - 0.06), color="white", lw=1.4)
    bot.text(
        0.05,
        sd + 0.05,
        "lateral flow at the\nbedrock contact",
        fontsize=6.3,
        color=INK,
        va="top",
        zorder=7,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85},
    )
    arrow(bot, (0.5, sd + 0.25), (0.5, sd + 0.55), color=C_FLUX, lw=0.9, ls=(0, (2, 2)))
    bot.text(
        0.53,
        sd + 0.42,
        "slow percolation",
        fontsize=6.3,
        color=INK,
        va="center",
        zorder=7,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85},
    )
    fc_mm = 1000 * fc * sd
    note(
        bot,
        1.05,
        0.03,
        f"Andosols / Histosols\n"
        f"θs {fmt(L['porosity_theta_s'])}\n"
        f"FC {fmt(L['field_capacity'])}\n"
        f"WP {fmt(L['wilting_point'])}\n"
        f"depth {fmt(L['soil_depth'], ' m')}\n"
        f"water at FC: {fc_mm:.0f} mm in {sd:.2f} m\n\n"
        f"per m³ vs default:\n FC ×{fc / D['smcref']:.1f}, WP ×{wp / D['smcwlt']:.1f},"
        f" θs ×{sat / D['smcmax']:.1f}\n"
        f"default column ×{2 / sd:.1f} deeper",
    )
    legend_soil(fig, 0.05)
    return fig


def fig_cloud(cfg: dict, lit: dict, dft: dict):
    plt = style()
    L, D, col = lit["cloud_forest"], dft["cloud_forest"], cfg["columns"]["cloud_forest"]
    ymax, depth_max = col["ymax_m"], 2.4
    fig, axs = new_figure(plt, [1.3, 1])
    for j in range(2):
        setup_axes(axs[0, j], axs[1, j], ymax, depth_max, j == 0)
    rng = np.random.default_rng(11)

    default_column(axs[0, 0], axs[1, 0], D, ymax, forest=True)
    title(axs[0, 0], "a", "Noah-MP default", f"MODIS {D['veg_class']} on STATSGO {D['soil_class']}")

    top, bot = axs[0, 1], axs[1, 1]
    hs = L["canopy_height"]
    stand = [
        (0.1, hs["min"]),
        (0.28, hs["median"]),
        (0.5, hs["max"]),
        (0.72, hs["median"]),
        (0.9, hs["min"] * 1.3),
    ]
    for x, h in stand:
        tree(top, x, h, rng, ymax, epiphytes=True)
    yc0, yc1 = hs["min"] * 0.4, hs["median"] * 1.45  # cloud bank through the middle of the stand
    cloud(top, 0.0, 1.0, yc0, yc1, rng)
    for y in np.linspace(yc0 + 1.5, yc1 - 1.5, 3):
        arrow(top, (-0.03, y), (0.14, y), color="#4b5563", lw=1.1)
    top.text(
        0.0, yc1 + 0.6, "cloud water (wind-driven)", fontsize=6.5, color="#4b5563", va="bottom", zorder=7
    )
    for x in (0.2, 0.4, 0.62, 0.82):  # fog drip
        for k in range(3):
            top.plot([x + 0.006 * k], [yc0 - 0.3 - 0.8 * k], marker="v", ms=2.4, color=C_FLUX, zorder=6, lw=0)
    for x in np.linspace(0.15, 0.85, 6):
        arrow(top, (x, ymax), (x, ymax * 0.9), lw=0.9)
    top.text(0.5, ymax * 1.01, "rain", ha="center", va="bottom", fontsize=6.8, color=C_FLUX)
    st, il, et = L["canopy_storage_capacity"], L["interception_loss"], L["ET"]
    note(
        top,
        1.05,
        ymax,
        f"height {hs['median']:.0f} m (range {hs['min']:.0f}–{hs['max']:.0f}; n={hs['n']})\n"
        f"LAI {fmt(L['LAI'], '', 1)}\n"
        f"canopy + epiphyte storage\n {st['min']:.0f}–{st['max']:.0f} mm (n={st['n']})\n"
        f"interception loss\n {il['median']:.0f} mm/yr ({il['q25']:.0f}–{il['q75']:.0f}; n={il['n']})\n"
        f"ET {et['median']:.0f} mm/yr (n={et['n']})",
    )
    note(
        top,
        1.05,
        ymax * 0.42,
        "not in Noah-MP:\n- cloud-water deposition\n  and fog drip\n- epiphyte water storage\n"
        "- shade and near-zero VPD\n  inside the cloud",
        color=C_MISSING,
    )
    title(top, "b", col["title"], f"literature, {L['_sites']} sites")

    org = L["organic_layer_thickness"]["median"]
    fc, sat = L["field_capacity"]["median"], L["porosity_theta_s"]["median"]
    soil_layer(bot, 0, org, 0, fc, sat, solid=C_ORGANIC, wp_known=False)
    bot.barh(org, 1, height=2.0 - org, align="edge", color="#efe7da", lw=0, zorder=1)
    bot.text(
        0.5,
        (org + 2.0) / 2,
        "mineral subsoil:\nno values in the literature table",
        ha="center",
        va="center",
        fontsize=6.5,
        color=MUTED,
    )
    bottom_line(bot)
    arrow(bot, (0.05, org * 0.55), (0.97, org * 0.55), color="white", lw=1.4)
    bot.text(0.05, org + 0.05, "lateral flow on steep slopes", fontsize=6.3, color=INK, va="top", zorder=7)
    note(
        bot,
        1.05,
        0.03,
        f"organic horizon\n {fmt(L['organic_layer_thickness'], ' m')}\n"
        f"θs {fmt(L['porosity_theta_s'])}\n"
        f"FC {fmt(L['field_capacity'])}\n"
        f"WP not measured (hatched)\n"
        f"bulk density\n {fmt(L.get('bulk_density'))} g cm⁻³\n\n"
        f"per m³ vs default:\n FC ×{fc / D['smcref']:.1f}, θs ×{sat / D['smcmax']:.1f}",
    )
    legend_soil(fig, 0.05)
    return fig


def export(cfg: dict) -> None:
    dst = Path(cfg["paper_repo"]).expanduser() / "figures" / "concepts"
    dst.mkdir(parents=True, exist_ok=True)
    for f in cfg["out"].iterdir():
        shutil.copy2(f, dst / f.name)
    print(f"copied {len(list(cfg['out'].iterdir()))} files → {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", action="store_true", help="copy outputs to the paper repo")
    args = ap.parse_args()
    cfg = load_cfg()
    nmp = nmp_module(cfg)
    lit, dft = literature(cfg), defaults(cfg, nmp)
    values_table(lit, dft).to_csv(cfg["out"] / "noahmp_concepts_values.csv", index=False)
    for name, fn in (("fig_concept_paramo_puna", fig_paramo), ("fig_concept_cloud_forest", fig_cloud)):
        fig = fn(cfg, lit, dft)
        for ext in ("png", "pdf"):
            fig.savefig(cfg["out"] / f"{name}.{ext}", dpi=250)
        print("wrote", name)
    if args.export:
        export(cfg)


if __name__ == "__main__":
    main()
