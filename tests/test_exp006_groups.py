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
