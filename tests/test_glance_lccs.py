"""GLanCE → MODIS C6 hierarchy nodes and node decisions → LCCS layers (EXP007)."""

from bridge_lc.data.glance_lccs import combine_lccs, node_labels
from bridge_lc.data.modis_lc import lccs_to_igbp

BASE = {
    "land_type": "vegetated",
    "urban": "not_urban",
    "hydrology_woody": "dryland_woody",
    "hydrology_herb": "dryland_herbaceous",
    "land_use_tree": "natural_open_forest",
    "land_use_grass": "natural_herbaceous",
    "leaf_phenology": "EBF",
}


def test_evergreen_broadleaf_dense_tree():
    n = node_labels({"L1": 5, "L2": 8, "Leaf_Type": 1, "Veg_Density": 3})
    assert n["canopy_ground"] == "tree_dense" and n["leaf_phenology"] == "EBF"
    assert int(lccs_to_igbp(*combine_lccs({**BASE, **n}))) == 2


def test_herbaceous_density_from_vcf_and_wetland():
    dense = node_labels({"L1": 7, "L2": 11, "vcf_nonveg": 20, "Veg_Modifier": '"Wetland"'})
    sparse = node_labels({"L1": 7, "L2": 11, "vcf_nonveg": 70})
    assert dense["canopy_ground"] == "groundcover_dense" and dense["hydrology_herb"] == "wetland_herbaceous"
    assert sparse["canopy_ground"] == "groundcover_sparse"
    d = {
        **BASE,
        "canopy_ground": "groundcover_dense",
        "ground_dense": "grass_dense",
        "hydrology_herb": "wetland_herbaceous",
    }
    assert int(lccs_to_igbp(*combine_lccs(d))) == 11  # permanent wetlands


def test_unknown_density_not_used():
    assert node_labels({"L1": 7, "L2": 11})["canopy_ground"] is None
    assert node_labels({"L1": 5, "L2": 8})["canopy_ground"] is None


def test_croplands_and_urban():
    n = node_labels({"L1": 7, "L2": 12, "vcf_nonveg": 10})
    assert n["land_use_grass"] == "croplands"
    d = {
        **BASE,
        "canopy_ground": "groundcover_dense",
        "ground_dense": "grass_dense",
        "land_use_grass": "croplands",
    }
    assert int(lccs_to_igbp(*combine_lccs(d))) == 12
    assert int(lccs_to_igbp(*combine_lccs({**d, "urban": "urban"}))) == 13


def test_open_and_sparse_trees_to_savannas():
    d = {**BASE, "canopy_ground": "tree_open"}
    assert int(lccs_to_igbp(*combine_lccs(d))) == 8
    assert int(lccs_to_igbp(*combine_lccs({**d, "canopy_ground": "tree_sparse"}))) == 9
    assert int(lccs_to_igbp(*combine_lccs({**d, "land_use_tree": "forest_cropland_mosaic"}))) == 14


def test_non_vegetated():
    assert int(lccs_to_igbp(*combine_lccs({**BASE, "land_type": "barren"}))) == 16
    assert int(lccs_to_igbp(*combine_lccs({**BASE, "land_type": "water"}))) == 17


def test_vectorised_combine_matches_scalar():
    import numpy as np

    from bridge_lc.data.glance_lccs import NODES, combine_lccs_arrays

    rng = np.random.default_rng(0)
    n = 4000
    idx = {k: rng.integers(0, len(v), n) for k, v in NODES.items()}
    tundra = rng.random(n) < 0.2
    a1, a2, a3 = combine_lccs_arrays(idx, tundra)
    for i in range(n):
        d = {k: NODES[k][idx[k][i]] for k in NODES}
        assert combine_lccs(d, bool(tundra[i])) == (a1[i], a2[i], a3[i]), d
