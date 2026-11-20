"""EXP008 pure helpers: legend folding and year matching."""

import importlib.util

import pytest

from bridge_lc.config import REPO_ROOT

pytest.importorskip("geopandas")
spec = importlib.util.spec_from_file_location("exp008", REPO_ROOT / "scripts/exp008_reference_patterns.py")
exp008 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp008)
cfg = exp008.load_yaml(exp008.CFG_PATH)


def test_fold_legends():
    assert exp008.fold([10, 9, 11, 14, -1], "IGBP17") == [
        "Grassland",
        "Open trees (savanna)",
        "Wetland",
        "Cropland / mosaic",
        None,
    ]
    assert exp008.fold([7, 12], "UMD13") == ["Open trees (savanna)", "Other"]
    assert exp008.fold([17, 20, 24], "USGS24") == ["Wetland", "Tundra", "Other"]


def test_every_legend_class_is_folded_into_the_eight_display_classes():
    for names, f in exp008.LEGENDS.values():
        assert set(names) <= set(f) and set(f.values()) <= set(exp008.FOLD)


@pytest.mark.parametrize(
    ("col", "year"),
    [
        ("grp_ECU_lc2000", 2001),
        ("grp_COL_lc2011", 2011),
        ("grp_PER_lc2015", 2015),
        ("grp_eco_minam_eco_2018", 2018),
        ("grp_COL_paramo25k", 2011),
        ("grp_eco_per", None),
    ],
)
def test_year_matching(col, year):
    assert exp008.source_year(col, cfg) == year
