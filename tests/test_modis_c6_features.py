"""MODIS C6 annual features (EXP007): smoothing, indices, feature layout."""

import numpy as np

from bridge_lc.features.modis_c6 import (
    annual_features,
    feature_names,
    fill_linear,
    indices,
    smooth,
    whittaker_matrix,
)


def test_feature_count_is_67():
    assert len(feature_names()) == 67


def test_whittaker_keeps_lines_and_constants():
    S = whittaker_matrix(73, 50.0)
    t = np.arange(73.0)
    np.testing.assert_allclose(
        S @ (2 + 0.1 * t), 2 + 0.1 * t, atol=1e-8
    )  # 2nd-difference penalty: lines pass


def test_fill_linear_interpolates_gaps():
    y = np.array([[1.0, np.nan, 3.0, np.nan]])
    np.testing.assert_allclose(fill_linear(y), [[1, 2, 3, 3]])


def test_smooth_reduces_noise():
    rng = np.random.default_rng(0)
    clean = 0.3 + 0.2 * np.sin(np.linspace(0, 2 * np.pi, 73))
    x = (clean + rng.normal(0, 0.05, 73))[None, :, None]
    x[0, 10:15, 0] = np.nan
    assert (
        np.abs(smooth(x, 10.0)[0, :, 0] - clean).mean()
        < np.abs(np.nan_to_num(x[0, :, 0], nan=0.3) - clean).mean()
    )


def test_evi2_and_ndsi_formulas():
    r = np.array([[[0.1, 0.5, 0.05, 0.08, 0.3, 0.2, 0.1]]])
    evi2, ndsi = indices(r)[0, 0, :2]
    assert abs(evi2 - (0.5 - 0.1) / (0.5 + 0.24 + 1)) < 1e-12
    assert abs(ndsi - (0.08 - 0.2) / (0.08 + 0.2)) < 1e-12


def test_snow_dates_counted_and_excluded():
    T = 73
    x = np.tile(np.array([0.05, 0.3, 0.04, 0.06, 0.2, 0.15, 0.1]), (1, T, 1)).astype(float)
    x[0, :20, 3], x[0, :20, 5] = 0.8, 0.05  # bright green, dark SWIR2 → NDSI ≈ 0.88 on 20 dates
    f = annual_features(x, lam=0.01)
    names = feature_names()
    assert 15 <= f[0, names.index("snow_count")] <= 25
    assert f[0, names.index("NDSI_p90")] < 0.4  # percentiles from snow-free dates


# ---- run 2 (EXP007b): weighted Whittaker over a multi-year window
def test_whittaker_weighted_matches_dense_solve():
    import numpy as np

    from bridge_lc.features.modis_c6 import whittaker_weighted

    rng = np.random.default_rng(0)
    T, lam = 40, 3.0
    y = rng.normal(size=(5, T))
    y[0, 5:12] = np.nan
    y[1, :3] = np.nan
    y[2, -4:] = np.nan
    z = whittaker_weighted(y, lam)
    D = np.diff(np.eye(T), n=2, axis=0)
    for r in range(5):
        w = (~np.isnan(y[r])).astype(float)
        ref = np.linalg.solve(np.diag(w) + lam * D.T @ D, np.where(w > 0, y[r], 0))
        assert np.allclose(z[r], ref, atol=1e-6)


def test_whittaker_weighted_no_gaps_equals_unweighted_operator():
    import numpy as np

    from bridge_lc.features.modis_c6 import whittaker_matrix, whittaker_weighted

    y = np.sin(np.linspace(0, 6, 73))[None, :]
    assert np.allclose(whittaker_weighted(y, 1.0), y @ whittaker_matrix(73, 1.0).T, atol=1e-8)


def test_whittaker_weighted_too_few_values_is_nan():
    import numpy as np

    from bridge_lc.features.modis_c6 import whittaker_weighted

    y = np.full((2, 10), np.nan)
    y[1, 4] = 1.0
    assert np.isnan(whittaker_weighted(y, 1.0)).all()
