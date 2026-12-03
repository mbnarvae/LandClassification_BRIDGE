"""GLanCE training attributes → MODIS C6 LCCS hierarchy nodes (Sulla-Menashe et al. 2019, Fig. 2), and the
node decisions → LCCS1 / LCCS2 / LCCS3 layers (Tables S2–S4) (EXP007).

GLanCE (Stanimirova et al. 2023) stores the STEP sites with its own legend, not with the STEP hierarchy
attributes, so each node label is translated here. Where GLanCE gives no cover fraction (herbaceous sites,
most shrub sites, some tree sites) the MOD44B VCF of the site and year is used: total vegetation =
100 − % non-vegetated, tree cover = % tree cover. Thresholds follow the LCCS definitions: dense > 60 %,
open 30–60 %, sparse 10–30 % (trees); dense ≥ 60 %, sparse 10–60 % (ground cover).
``None`` = site not used for that node.
"""

from __future__ import annotations

import math

NODES = {
    "land_type": ["barren", "snow_ice", "water", "vegetated"],
    "canopy_ground": ["tree_dense", "tree_open", "tree_sparse", "groundcover_dense", "groundcover_sparse"],
    "ground_dense": ["shrub_dense", "shrub_grass_mix", "grass_dense"],
    "ground_sparse": ["sparse_shrub", "sparse_grass"],
    "leaf_phenology": ["ENF", "EBF", "DNF", "DBF", "mix_broad_needle", "mix_evergreen_deciduous"],
    "hydrology_woody": ["dryland_woody", "wetland_woody"],
    "hydrology_herb": ["dryland_herbaceous", "wetland_herbaceous"],
    "land_use_tree": ["natural_open_forest", "forest_cropland_mosaic"],
    "land_use_grass": ["natural_herbaceous", "herbaceous_cropland_mosaic", "croplands"],
    "urban": ["not_urban", "urban"],
}


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _modifiers(v) -> set[str]:
    if _nan(v):
        return set()
    return {m.strip().strip('"').lower() for m in str(v).split(",")}


def node_labels(r: dict) -> dict:
    """One GLanCE site-year (L1, L2, Leaf_Type, Veg_Density, Veg_Modifier, VCF tree / non-vegetated %)
    → label per node (``None`` where the site carries no information for that node)."""
    l1, l2 = r.get("L1"), r.get("L2")
    dens, leaf, mods = r.get("Veg_Density"), r.get("Leaf_Type"), _modifiers(r.get("Veg_Modifier"))
    tree_pct, nonveg = r.get("vcf_tree"), r.get("vcf_nonveg")
    veg_pct = None if _nan(nonveg) else 100.0 - nonveg
    wet = bool(mods & {"wetland", "mangrove"})
    crop = "cropland" in mods
    out = dict.fromkeys(NODES)
    out["urban"] = "urban" if l1 == 3 else "not_urban"
    out["land_type"] = {
        1: "water",
        2: "snow_ice",
        4: "barren",
        5: "vegetated",
        6: "vegetated",
        7: "vegetated",
    }.get(l1)
    if l1 == 5:  # trees
        cls = {3: "tree_dense", 2: "tree_open", 1: "tree_sparse"}.get(None if _nan(dens) else int(dens))
        if cls is None and not _nan(tree_pct):
            cls = (
                "tree_dense"
                if tree_pct > 60
                else "tree_open"
                if tree_pct >= 30
                else "tree_sparse"
                if tree_pct >= 10
                else None
            )
        out["canopy_ground"] = cls
        phen = {8: "E", 7: "D", 9: "M"}.get(l2)
        lt = {1: "B", 2: "N", 3: "M"}.get(None if _nan(leaf) else int(leaf))
        if lt == "M" or (phen == "M" and lt == "N"):
            out["leaf_phenology"] = "mix_broad_needle"
        elif phen == "M" and lt == "B":
            out["leaf_phenology"] = "mix_evergreen_deciduous"
        elif phen in ("E", "D") and lt in ("B", "N"):
            out["leaf_phenology"] = {"EN": "ENF", "EB": "EBF", "DN": "DNF", "DB": "DBF"}[phen + lt]
        out["hydrology_woody"] = "wetland_woody" if wet else "dryland_woody"
        if cls in ("tree_open", "tree_sparse"):
            out["land_use_tree"] = "forest_cropland_mosaic" if crop else "natural_open_forest"
    elif l1 in (6, 7):  # shrubs, herbaceous
        if veg_pct is not None and veg_pct >= 10:
            out["canopy_ground"] = "groundcover_dense" if veg_pct >= 60 else "groundcover_sparse"
        if l1 == 6:
            out["ground_dense"] = "shrub_dense" if dens == 3 else "shrub_grass_mix"
            out["ground_sparse"] = "sparse_shrub"
            out["hydrology_woody"] = "wetland_woody" if wet else "dryland_woody"
        else:
            out["ground_dense"] = "grass_dense"
            out["ground_sparse"] = "sparse_grass"
            out["hydrology_herb"] = "wetland_herbaceous" if wet else "dryland_herbaceous"
            out["land_use_grass"] = (
                "croplands" if l2 == 12 else "herbaceous_cropland_mosaic" if crop else "natural_herbaceous"
            )
    return out


LEAF_TO_LCCS1 = {
    "ENF": 11,
    "EBF": 12,
    "DNF": 13,
    "DBF": 14,
    "mix_broad_needle": 15,
    "mix_evergreen_deciduous": 16,
}


def combine_lccs(d: dict, tundra: bool = False) -> tuple[int, int, int]:
    """Node decisions (one class per node) → (LCCS1, LCCS2, LCCS3) codes of Tables S2–S4."""
    lt = d["land_type"]
    if lt in ("barren", "snow_ice", "water"):
        code = {"barren": 1, "snow_ice": 2, "water": 3}[lt]
        return code, (9 if d["urban"] == "urban" else code), code
    cg = d["canopy_ground"]
    if cg == "tree_dense":
        p1, p2, p3 = LEAF_TO_LCCS1[d["leaf_phenology"]], 10, 10
    elif cg in ("tree_open", "tree_sparse"):
        p1 = 21 if cg == "tree_open" else 22
        p2 = 25 if d["land_use_tree"] == "forest_cropland_mosaic" else 20
        p3 = 20
    else:
        sub = d["ground_dense"] if cg == "groundcover_dense" else d["ground_sparse"]
        p1 = {
            "shrub_dense": 41,
            "shrub_grass_mix": 42,
            "grass_dense": 31,
            "sparse_shrub": 43,
            "sparse_grass": 32,
        }[sub]
        if p1 in (31, 32):
            p2 = {"natural_herbaceous": 30, "herbaceous_cropland_mosaic": 35, "croplands": 36}[
                d["land_use_grass"]
            ]
            p3 = 50 if d["hydrology_herb"] == "wetland_herbaceous" else (51 if tundra else 30)
        else:
            p2, p3 = 40, (51 if tundra else 40)
    if p1 not in (31, 32) and d.get("hydrology_woody") == "wetland_woody" and p1 not in (1, 2, 3):
        p3 = 27
    if d["urban"] == "urban":
        p2 = 9
    return p1, p2, p3


def combine_lccs_arrays(idx: dict, tundra=None):
    """Vectorised ``combine_lccs``: ``idx[node]`` = integer class index into ``NODES[node]`` per pixel.

    Returns (LCCS1, LCCS2, LCCS3) uint8 arrays; same rules as ``combine_lccs``.
    """
    import numpy as np

    def is_(node, name):
        return idx[node] == NODES[node].index(name)

    lt = idx["land_type"]
    shape = lt.shape
    tundra = np.zeros(shape, bool) if tundra is None else np.asarray(tundra, bool)
    p1 = np.zeros(shape, np.uint8)
    p2 = np.zeros(shape, np.uint8)
    p3 = np.zeros(shape, np.uint8)
    leaf_codes = np.array([LEAF_TO_LCCS1[n] for n in NODES["leaf_phenology"]], np.uint8)
    dense = is_("canopy_ground", "tree_dense")
    openf = is_("canopy_ground", "tree_open") | is_("canopy_ground", "tree_sparse")
    gd = is_("canopy_ground", "groundcover_dense")
    sub_dense = np.array([41, 42, 31], np.uint8)[idx["ground_dense"]]  # shrub_dense, mix, grass_dense
    sub_sparse = np.array([43, 32], np.uint8)[idx["ground_sparse"]]  # sparse_shrub, sparse_grass
    ground = np.where(gd, sub_dense, sub_sparse)
    p1 = np.where(
        dense,
        leaf_codes[idx["leaf_phenology"]],
        np.where(openf, np.where(is_("canopy_ground", "tree_open"), 21, 22), ground),
    ).astype(np.uint8)
    herb = np.isin(p1, (31, 32))
    lu_grass = np.array([30, 35, 36], np.uint8)[idx["land_use_grass"]]
    lu_tree = np.where(is_("land_use_tree", "forest_cropland_mosaic"), 25, 20)
    p2 = np.where(dense, 10, np.where(openf, lu_tree, np.where(herb, lu_grass, 40))).astype(np.uint8)
    wet_herb = is_("hydrology_herb", "wetland_herbaceous")
    wet_woody = is_("hydrology_woody", "wetland_woody")
    p3 = np.where(
        dense,
        10,
        np.where(
            openf,
            20,
            np.where(herb, np.where(wet_herb, 50, np.where(tundra, 51, 30)), np.where(tundra, 51, 40)),
        ),
    )
    p3 = np.where(~herb & wet_woody, 27, p3).astype(np.uint8)
    nonveg = lt != NODES["land_type"].index("vegetated")
    code = np.array([1, 2, 3, 0], np.uint8)[lt]
    p1, p2, p3 = (np.where(nonveg, code, a).astype(np.uint8) for a in (p1, p2, p3))
    p2 = np.where(is_("urban", "urban"), 9, p2).astype(np.uint8)
    return p1, p2, p3
