import numpy as np

from bridge_lc.evaluation.period import in_period, interval_contains, reference_years

SOURCES = {
    "land_cover": {"kind": "land_cover", "year": {"ECU": 2020, "COL": 2018, "PER": 2015}},
    "ecosystem": {"kind": "ecosystem", "year": {"ECU": 2013, "COL": 2024, "PER": 2018}},
    "col_paramo_25k": {"kind": "land_cover", "year": 2011},
    "bofedal_inventory": {"kind": "ecosystem", "year": 2021},
    "igbp": {"kind": "land_cover", "year": 2020},
}
TARGETS = {"grp_lc": "land_cover", "grp_eco": "ecosystem", "grp_nat": "composite", "igbp_official": "igbp"}
GAP = {"land_cover": 3, "ecosystem": 5, "field": 1}


def test_simple_targets_follow_country_editions():
    y, k = reference_years("grp_lc", ["ECU", "COL", "PER", None], SOURCES, TARGETS)
    np.testing.assert_array_equal(y[:3], [2020, 2018, 2015])
    assert np.isnan(y[3])
    ok = in_period(y, k, 2020, GAP)
    assert ok.tolist() == [True, True, False, False]  # Peru 2015 land cover: 5 years > 3


def test_ecosystem_gap_and_unknown_target():
    y, k = reference_years("grp_eco", ["ECU", "COL", "PER"], SOURCES, TARGETS)
    assert in_period(y, k, 2020, GAP).tolist() == [False, True, True]  # MAATE 2013 out, IDEAM 2024 in
    y, k = reference_years("not_a_reference", ["ECU"], SOURCES, TARGETS)
    assert not in_period(y, k, 2020, GAP).any()


def test_composite_takes_the_year_of_the_deciding_source():
    country = ["ECU", "ECU", "COL", "PER", "PER"]
    nat = ["paramo", "paramo", "wetland", "wetland", "puna"]
    lc = ["paramo", "agriculture", "pasture", None, None]
    eco = ["paramo", "paramo", "paramo", "puna", "puna"]
    y, k = reference_years(
        "grp_nat", country, SOURCES, TARGETS, grp_nat=nat, grp_lc=lc, grp_eco=eco, imagery_year=2020
    )
    # land cover (2020) / ecosystem (2013) / Colombia 1:25k (2011) / bofedal (2021) / ecosystem (2018)
    np.testing.assert_array_equal(y, [2020, 2013, 2011, 2021, 2018])
    assert in_period(y, k, 2020, GAP).tolist() == [True, False, False, True, True]


def test_composite_agreeing_sources_take_the_closest_year():
    # Peru puna given by land cover 2015 AND ecosystems 2018: supported in period by the 2018 map
    y, k = reference_years(
        "grp_nat",
        ["PER"],
        SOURCES,
        TARGETS,
        grp_nat=["puna"],
        grp_lc=["puna"],
        grp_eco=["puna"],
        imagery_year=2020,
    )
    assert y.tolist() == [2018] and in_period(y, k, 2020, GAP).tolist() == [True]


def test_interval_contains():
    assert interval_contains([2015, 2021, 1994], [2020, 2022, 2019], 2020).tolist() == [True, False, False]
