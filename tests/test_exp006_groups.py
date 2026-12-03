"""EXP006 label → group rules: regressions found in the 2026-11-18 ecohydrology review."""

import importlib.util

import pytest

from bridge_lc.config import REPO_ROOT, load_yaml

pytest.importorskip("geopandas")
spec = importlib.util.spec_from_file_location("exp006", REPO_ROOT / "scripts/exp006_glance_andes.py")
exp006 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp006)
G = load_yaml(REPO_ROOT / "experiments/exp006_glance_andes/label_groups.yaml")


@pytest.mark.parametrize(
    ("label", "group"),
    [
        ("HERBAZAL HUMEDO MONTANO ALTO SUPERIOR DEL PARAMO", "paramo"),  # not water ("supeRIOr")
        ("TERRITORIO ARTIFICIALIZADO", "urban"),  # not water ("territoRIO")
        ("ARBUSTAL SIEMPREVERDE RIPARIO DE LA CORDILLERA ORIENTAL DE LOS ANDES", "shrubland"),
        ("RIO DE AGUAS BLANCAS", "water"),
        ("LAGOS Y LAGUNAS", "water"),
        ("BOSQUE INUNDABLE ANDINO", "forest"),  # structure first; hydrology in wet_flag
        ("ARBUSTAL INUNDABLE ANDINO", "shrubland"),
        ("HERBAZAL INUNDABLE DEL PARAMO", "wetland"),
        ("BOFEDAL", "wetland"),
        ("TURBERA ANDINA", "wetland"),
        ("BOSQUE FRAGMENTADO CON VEGETACION SECUNDARIA", "forest"),
        ("PAJONAL DE PUNA HUMEDA", "puna"),
        ("MATORRAL DE PUNA SECA", "puna"),
        ("JALCA", "paramo"),
        ("ROSETAL CAULESCENTE Y HERBAZAL DEL PARAMO (FRAILEJONES)", "paramo"),
        ("BOSQUE SIEMPREVERDE DEL PARAMO", "forest"),
        ("AGROECOSISTEMA GANADERO", "pasture"),
        ("ZONA URBANA", "urban"),
        ("COMPLEJOS ROCOSOS ANDINOS", "bare"),
        ("ECOSISTEMA", None),
    ],
)
def test_ecosystem_rules(label, group):
    assert exp006.eco_group(label, G["ecosystems"]) == group


def test_bare_and_dry_forest_never_override_land_cover():
    assert "bare" not in G["eco_override_groups"] and "dry_forest" not in G["eco_override_groups"]


@pytest.mark.parametrize(
    ("code", "group"),
    [
        ("231", "pasture"),
        ("3211", "herbaceous_other"),
        ("412", "wetland"),
        ("334", None),
        ("99", None),
        ("3132", "forest"),
    ],
)
def test_clc_rules(code, group):
    assert exp006.clc_group(code, G["col_clc"]) == group


@pytest.mark.parametrize(
    ("label", "group"),
    [  # Peru, Cobertura Vegetal 2015 (per_land_cover rules first), added 2026-11-19
        ("PAJONAL ANDINO", "puna"),
        ("HERBAZAL HIDROFITICO", "wetland"),
        ("AREAS DE NO BOSQUE AMAZONICO", "deforested_amazon"),  # own group (review 2026-11-20)
        ("AREA ALTOANDINA CON ESCASA Y SIN VEGETACION", "bare"),
        ("JALCA", "paramo"),
        ("BOSQUE XERICO INTERANDINO", "dry_forest"),
    ],
)
def test_peru_land_cover_2015_groups(label, group):
    assert exp006.eco_group(label, G["per_land_cover"] + G["ecosystems"]) == group


@pytest.mark.parametrize(
    ("label", "group"),
    [  # MINAM national ecosystem map 2018
        ("GLACIAR", "snow_ice"),
        ("ZONA PERIGLACIAR Y GLACIAR", "bare"),  # periglacial stays bare
        ("PANTANO HERBACEO-ARBUSTIVO", "wetland"),
        ("PASTIZALES/HERBAZALES", "herbaceous_other"),
    ],
)
def test_minam_2018_groups(label, group):
    assert exp006.eco_group(label, G["ecosystems"]) == group


def _combine(lc_group, eco_label, country="PER"):
    """national_columns on one synthetic Peru point (2015 land-cover label + 2018 ecosystem label)."""
    import pandas as pd

    lc_label = {
        "wetland": "BOFEDAL",
        "bare": "AREA ALTOANDINA CON ESCASA Y SIN VEGETACION",
        "shrubland": "MATORRAL ARBUSTIVO",
        "puna": "PAJONAL ANDINO",
        "paramo": "PARAMO",
    }[lc_group]
    cfg = {"land_cover": {"PER": [{"year": 2015, "label": "CobVeg2013"}]}}
    G2 = dict(G, compare_edition={"PER": 2015})
    g = pd.DataFrame({"country": [country], "lc2015_label": [lc_label], "eco_minam_eco_2018": [eco_label]})
    return exp006.national_columns(g, cfg, G2).iloc[0]


@pytest.mark.parametrize(
    ("lc", "eco", "expected"),
    [
        ("wetland", "PAJONAL DE PUNA HUMEDA", "wetland"),  # specific land cover is kept
        ("bare", "PARAMO", "bare"),
        ("puna", "JALCA", "paramo"),  # northern pajonal andino corrected to jalca
        ("shrubland", "PAJONAL DE PUNA HUMEDA", "puna"),  # refined, structure kept in grp_struct
    ],
)
def test_override_precedence(lc, eco, expected):
    r = _combine(lc, eco)
    assert r.grp_nat == expected
    if lc == "shrubland":
        assert r.grp_struct == "shrubland"


def test_high_andean_forest_flag():
    assert bool(_combine("puna", "BOSQUE RELICTO ALTOANDINO (QUENOAL Y OTROS)").high_andean_forest)
