"""Pure helpers of scripts/fig_noahmp_concepts.py (literature summaries shown in the concept figures)."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("yaml")
_P = Path(__file__).resolve().parents[1] / "scripts/fig_noahmp_concepts.py"
_spec = importlib.util.spec_from_file_location("fig_noahmp_concepts", _P)
M = importlib.util.module_from_spec(_spec)
sys.modules["fig_noahmp_concepts"] = M
_spec.loader.exec_module(M)


def test_lit_stat_uses_range_midpoint_and_extremes():
    df = pd.DataFrame(
        {
            "variable": ["fc", "fc", "fc", "wp"],
            "value": [0.6, None, 0.5, 0.3],
            "value_min": [None, 0.6, None, None],
            "value_max": [None, 0.8, None, None],
        }
    )
    s = M.lit_stat(df, "fc")
    assert s["n"] == 3
    assert s["median"] == pytest.approx(0.6)  # 0.5, 0.6 and midpoint 0.7
    assert s["min"] == pytest.approx(0.5) and s["max"] == pytest.approx(0.8)
    assert M.lit_stat(df, "missing") is None


def test_fmt_drops_iqr_for_small_n():
    assert M.fmt(None) == "n/a"
    assert M.fmt({"median": 1.2, "q25": 1.0, "q75": 1.5, "n": 2}, " m", 1) == "1.2 m (n=2)"
    assert M.fmt({"median": 0.62, "q25": 0.56, "q75": 0.66, "n": 43}) == "0.62 (0.56–0.66; n=43)"
