"""LCCS → IGBP rules read from the official MCD12Q1 (EXP007): one case per rule and precedence."""

import pytest

from bridge_lc.data.modis_lc import lccs_to_igbp


@pytest.mark.parametrize(
    ("p1", "p2", "p3", "igbp"),
    [
        (31, 30, 30, 10),  # dense herbaceous → grasslands
        (32, 30, 51, 10),  # tundra in LCCS3 does not change the class
        (12, 10, 10, 2),
        (22, 20, 20, 9),
        (21, 20, 20, 8),
        (16, 10, 10, 5),
        (41, 40, 40, 6),
        (43, 40, 40, 7),
        (1, 1, 1, 16),
        (2, 2, 2, 15),
        (3, 3, 3, 17),
        (31, 36, 30, 12),  # croplands
        (22, 25, 20, 14),  # forest / cropland mosaic
        (31, 35, 30, 14),  # natural herbaceous / cropland mosaic
        (12, 10, 27, 11),  # woody wetland beats forest
        (31, 30, 50, 11),  # herbaceous wetland
        (1, 9, 1, 13),  # urban beats barren
        (22, 9, 20, 13),
    ],
)
def test_lccs_to_igbp(p1, p2, p3, igbp):
    assert int(lccs_to_igbp(p1, p2, p3)) == igbp
