"""MODIS Collection 6 land cover (MCD12Q1): LCCS layers → IGBP.

The paper (Sulla-Menashe et al. 2019, RSE 222:183–194) defines the three LCCS layers and the IGBP legend
(Supplementary Tables S1–S4) but does not print the rules that combine the layers into IGBP. The rules
below were read from the official product: over the CO/EC/PE Andes ≥ 1500 m in 2018 (3,166,086 pixels,
47 combinations of LC_Prop1/2/3), every combination maps to one LC_Type1 class, and these rules
reproduce all of them (EXP007).

Precedence: urban (LCCS2) > barren / snow / water (LCCS1) > wetlands (LCCS3)
> croplands / mosaics (LCCS2) > LCCS1.
"""

from __future__ import annotations

import numpy as np

# LCCS1 land-cover code → IGBP when no land-use or hydrology class takes precedence
LCCS1_TO_IGBP = {
    1: 16,  # barren
    2: 15,  # permanent snow and ice
    3: 17,  # water bodies
    11: 1,  # evergreen needleleaf forests
    12: 2,  # evergreen broadleaf forests
    13: 3,  # deciduous needleleaf forests
    14: 4,  # deciduous broadleaf forests
    15: 5,  # mixed broadleaf / needleleaf forests → mixed forests
    16: 5,  # mixed broadleaf evergreen / deciduous forests → mixed forests
    21: 8,  # open forests → woody savannas
    22: 9,  # sparse forests → savannas
    31: 10,  # dense herbaceous → grasslands
    32: 10,  # sparse herbaceous → grasslands
    41: 6,  # dense shrublands → closed shrublands
    42: 7,  # shrubland / grassland mosaics → open shrublands
    43: 7,  # sparse shrublands → open shrublands
}
LCCS2_URBAN = 9
LCCS2_CROPLANDS = 36
LCCS2_MOSAICS = (25, 35)  # forest / cropland and natural herbaceous / cropland mosaics
LCCS3_WETLANDS = (27, 50)  # woody and herbaceous wetlands
UNCLASSIFIED = 255


def lccs_to_igbp(lccs1, lccs2, lccs3) -> np.ndarray:
    """Vectorised LCCS1/2/3 → IGBP (LC_Type1). Unknown combinations → 255."""
    p1, p2, p3 = (np.asarray(a) for a in (lccs1, lccs2, lccs3))
    out = np.full(np.broadcast(p1, p2, p3).shape, UNCLASSIFIED, dtype=np.uint8)
    for code, igbp in LCCS1_TO_IGBP.items():
        out[p1 == code] = igbp
    out[np.isin(p2, LCCS2_MOSAICS) & ~np.isin(p1, (1, 2, 3))] = 14
    out[(p2 == LCCS2_CROPLANDS) & ~np.isin(p1, (1, 2, 3))] = 12
    out[np.isin(p3, LCCS3_WETLANDS) & ~np.isin(p1, (1, 2, 3))] = 11
    out[p2 == LCCS2_URBAN] = 13
    return out
