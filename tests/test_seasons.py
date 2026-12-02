import numpy as np
import pytest

from bridge_lc.data.seasons import (
    season_windows,
    window_dates,
    window_label,
    window_mid,
    window_months,
    window_sums,
)

# TerraClimate 2011–2020 means (mm / month) at two EXP009 transect ends (2026-12-02 check)
SOUTH_PERU = [254, 260, 189, 90, 17, 8, 6, 13, 42, 91, 72, 188]  # one wet season
COLOMBIA_EAST = [52, 119, 202, 392, 575, 581, 533, 394, 253, 336, 331, 116]  # wet mid-year


def test_unimodal_south_peru():
    w = season_windows(SOUTH_PERU, 4)
    assert window_label(w["dry"]) == "May–Aug"
    assert window_label(w["wet"]) == "Dec–Mar"


def test_colombia_is_reversed_relative_to_peru():
    w = season_windows(COLOMBIA_EAST, 4)
    assert window_label(w["dry"]) == "Dec–Mar"
    assert window_label(w["wet"]) == "May–Aug"


def test_window_sums_wrap_and_checks():
    s = window_sums(np.arange(12), 2)
    assert s[11] == 11 + 0 and s[0] == 0 + 1
    with pytest.raises(ValueError):
        window_sums(np.arange(11), 2)
    with pytest.raises(ValueError):
        window_sums(np.arange(12), 12)


def test_window_dates_cross_year():
    assert window_dates(11, 4, 2020) == ("2019-12-01", "2020-03-31")
    assert window_dates(5, 4, 2020) == ("2020-06-01", "2020-09-30")
    assert window_dates(0, 2, 2020) == ("2020-01-01", "2020-02-29")
    assert window_months(10, 4) == [10, 11, 0, 1]


def test_window_mid():
    assert window_mid(5, 4, 2020) == [31, 6, 2020]  # Jun–Sep → end of July
    assert window_mid(11, 3, 2020) == [15, 0, 2020]  # Dec–Feb → mid January
    assert window_mid(11, 4, 2020) == [31, 0, 2020]  # Dec–Mar → end of January
