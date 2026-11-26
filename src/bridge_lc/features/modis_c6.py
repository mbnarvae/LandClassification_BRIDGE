"""Annual features of the MODIS C6 land-cover algorithm (Sulla-Menashe et al. 2019, §2.1, Table S5).

Per pixel and year: 5-day NBAR series (7 bands) → gap-filled and smoothed → per band (blue excluded) and
per spectral index (EVI2, NDSI, NDWI, NDII1, NDII2): 10/33/50/67/90 % percentiles and standard deviation
(66 features) + number of snow-flagged dates (67th). Percentiles and std use snow-free dates when more
than 10 exist, otherwise all dates.

Smoothing: the paper uses a penalised smoothing spline without giving its parameters. Here a Whittaker
smoother (second-order difference penalty, the discrete form of a penalised spline; Eilers 2003) is
applied after linear interpolation of missing dates, so one fixed matrix smooths every pixel at once.
Snow flag: NDSI of the smoothed data > ``snow_ndsi`` (paper: "based on NDSI", threshold not given; 0.4 is
the usual MODIS snow threshold). Pure numpy; arrays are (pixels, dates, bands) with NaN for missing.
"""

from __future__ import annotations

import numpy as np

BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]  # red, NIR, blue, green, SWIR1, SWIR2, SWIR3
FEATURE_BANDS = ["B1", "B2", "B4", "B5", "B6", "B7"]  # blue excluded
INDICES = ["EVI2", "NDSI", "NDWI", "NDII1", "NDII2"]
PERCENTILES = (10, 33, 50, 67, 90)


def whittaker_matrix(n: int, lam: float) -> np.ndarray:
    """Smoothing operator S = (I + λ DᵀD)⁻¹ for a series of length n (D = second differences)."""
    D = np.diff(np.eye(n), n=2, axis=0)
    return np.linalg.inv(np.eye(n) + lam * D.T @ D)


def fill_linear(y: np.ndarray) -> np.ndarray:
    """Linear interpolation of NaNs along axis 1 (dates); ends take the nearest valid value.

    ``y``: (pixels, dates). Rows without any valid value stay NaN.
    """
    y = np.asarray(y, float).copy()
    n = y.shape[1]
    t = np.arange(n)
    for i in np.where(np.isnan(y).any(1))[0]:
        ok = ~np.isnan(y[i])
        if ok.sum() == 0:
            continue
        y[i] = np.interp(t, t[ok], y[i, ok])
    return y


def smooth(series: np.ndarray, lam: float) -> np.ndarray:
    """(pixels, dates, bands) with NaN → gap-filled, Whittaker-smoothed series of the same shape."""
    P, T, B = series.shape
    S = whittaker_matrix(T, lam)
    out = np.empty_like(series, dtype=float)
    for b in range(B):
        out[:, :, b] = fill_linear(series[:, :, b]) @ S.T
    return out


def whittaker_weighted(y: np.ndarray, lam: float, min_valid: int = 2) -> np.ndarray:
    """Weighted Whittaker smoother, vectorised over rows: solves (W + λ DᵀD) z = W y per row.

    ``y``: (rows, dates) with NaN for missing dates (weight 0, so gaps are filled by the smoother itself, not by
    prior linear interpolation). D = second differences, i.e. the discrete penalised smoothing spline (Eilers
    2003). Banded Cholesky (bandwidth 2) run date by date for all rows at once. Rows with fewer than
    ``min_valid`` values → NaN.
    """
    y = np.asarray(y, float)
    n, T = y.shape
    w = (~np.isnan(y)).astype(float)
    b = np.where(w > 0, y, 0.0)
    # bands of DᵀD for second differences
    m0 = np.full(T, 6.0)
    m0[[0, -1]] = 1.0
    m0[[1, -2]] = 5.0
    m1 = np.full(T - 1, -4.0)
    m1[[0, -1]] = -2.0
    m2 = np.ones(T - 2)
    a0 = w + lam * m0 + 1e-10  # (n, T); tiny ridge keeps all-missing rows solvable (they are set to NaN)
    a1 = np.broadcast_to(lam * m1, (n, T - 1))
    a2 = np.broadcast_to(lam * m2, (n, T - 2))
    d = np.empty((n, T))  # L diagonal
    l1 = np.zeros((n, T))  # L[i, i-1]
    l2 = np.zeros((n, T))  # L[i, i-2]
    for i in range(T):
        if i >= 2:
            l2[:, i] = a2[:, i - 2] / d[:, i - 2]
        if i >= 1:
            l1[:, i] = (a1[:, i - 1] - (l2[:, i] * l1[:, i - 1] if i >= 2 else 0.0)) / d[:, i - 1]
        d[:, i] = np.sqrt(a0[:, i] - l1[:, i] ** 2 - l2[:, i] ** 2)
    u = np.empty((n, T))  # L u = b
    for i in range(T):
        s = b[:, i].copy()
        if i >= 1:
            s -= l1[:, i] * u[:, i - 1]
        if i >= 2:
            s -= l2[:, i] * u[:, i - 2]
        u[:, i] = s / d[:, i]
    z = np.empty((n, T))  # Lᵀ z = u
    for i in range(T - 1, -1, -1):
        s = u[:, i].copy()
        if i + 1 < T:
            s -= l1[:, i + 1] * z[:, i + 1]
        if i + 2 < T:
            s -= l2[:, i + 2] * z[:, i + 2]
        z[:, i] = s / d[:, i]
    z[w.sum(1) < min_valid] = np.nan
    return z


def smooth_window(series: np.ndarray, lam: float, keep: slice | None = None) -> np.ndarray:
    """(pixels, dates, bands) with NaN → weighted-Whittaker smoothed series; ``keep`` selects the dates returned
    (e.g. the middle year of a 3-year window)."""
    P, T, B = series.shape
    out = np.empty_like(series, dtype=float)
    for k in range(B):
        out[:, :, k] = whittaker_weighted(series[:, :, k], lam)
    return out if keep is None else out[:, keep]


def indices(refl: np.ndarray) -> np.ndarray:
    """Table S5 indices from reflectance (pixels, dates, 7 bands as BANDS, unit reflectance)."""
    b = {name: refl[..., i] for i, name in enumerate(BANDS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.stack(
            [
                (b["B2"] - b["B1"]) / (b["B2"] + 2.4 * b["B1"] + 1),
                (b["B4"] - b["B6"]) / (b["B4"] + b["B6"]),
                (b["B2"] - b["B5"]) / (b["B2"] + b["B5"]),
                (b["B2"] - b["B6"]) / (b["B2"] + b["B6"]),
                (b["B2"] - b["B7"]) / (b["B2"] + b["B7"]),
            ],
            axis=-1,
        )
    return out


def feature_names() -> list[str]:
    names = [f"{v}_p{p}" for v in FEATURE_BANDS + INDICES for p in PERCENTILES]
    names += [f"{v}_std" for v in FEATURE_BANDS + INDICES]
    return names + ["snow_count"]


def annual_features(
    series: np.ndarray, lam: float = 10.0, snow_ndsi: float = 0.4, snow_free_min: int = 10
) -> np.ndarray:
    """(pixels, dates, 7) reflectance with NaN → (pixels, 67) features in ``feature_names()`` order.

    Run 1: per-year series, linear gap fill + Whittaker (``smooth``)."""
    return features_from_smoothed(smooth(series, lam), snow_ndsi, snow_free_min)


def annual_features_window(
    window: np.ndarray, keep: slice, lam: float, snow_ndsi: float = 0.4, snow_free_min: int = 10
) -> np.ndarray:
    """Run 2: (pixels, dates of previous + target + next year, 7) → weighted Whittaker over the whole window,
    features from the target-year dates ``keep`` only (gaps filled from the neighbouring years)."""
    return features_from_smoothed(smooth_window(window, lam, keep), snow_ndsi, snow_free_min)


def features_from_smoothed(sm: np.ndarray, snow_ndsi: float = 0.4, snow_free_min: int = 10) -> np.ndarray:
    """Smoothed (pixels, dates, 7) → 67 features (percentiles / std of snow-free dates if > ``snow_free_min``)."""
    series = sm
    idx = indices(sm)
    snow = idx[..., INDICES.index("NDSI")] > snow_ndsi
    vals = np.concatenate([sm[..., [BANDS.index(b) for b in FEATURE_BANDS]], idx], axis=-1)  # (P, T, 11)
    use_free = ((~snow).sum(1) > snow_free_min)[:, None, None]
    masked = np.where(use_free & snow[..., None], np.nan, vals)
    with np.errstate(all="ignore"):
        pct = np.nanpercentile(masked, PERCENTILES, axis=1)  # (5, P, 11)
        std = np.nanstd(masked, axis=1)  # (P, 11)
    pct = pct.transpose(1, 2, 0).reshape(len(series), -1)  # var-major, then percentile
    return np.concatenate([pct, std, snow.sum(1, keepdims=True).astype(float)], axis=1)
