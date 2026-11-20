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
    """(pixels, dates, 7) reflectance with NaN → (pixels, 67) features in ``feature_names()`` order."""
    sm = smooth(series, lam)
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
