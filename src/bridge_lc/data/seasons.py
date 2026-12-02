"""Season windows from a monthly precipitation climatology (EXP009b).

The tropical Andes do not share one rainfall regime: southern and central Peru have one wet season (Dec–Mar),
Colombia has two (Apr–May, Oct–Nov) and the Amazon-facing slopes of Ecuador are wet almost all year. A single
"dry = Jun–Sep, wet = Dec–Mar" window (EXP009) is therefore reversed in parts of the zone. Each place gets
its own windows: the driest and the wettest run of ``n`` consecutive months of its climatology, so "dry" and
"wet" mean the same thing (driest / wettest part of the year) under every regime. Pure numpy.

Months are 0-based (0 = January). A window that runs past December starts in the year before the imagery year
(Dec 2019 – Mar 2020 for 2020), as the fixed EXP009 wet season did.
"""

from __future__ import annotations

import calendar

import numpy as np

MONTH_ABBR = [calendar.month_abbr[m] for m in range(1, 13)]


def window_sums(monthly, n: int = 4) -> np.ndarray:
    """Sum of ``n`` consecutive months starting at each month (wrapping over the year end) → (12,)."""
    m = np.asarray(monthly, float)
    if m.shape != (12,):
        raise ValueError(f"need 12 monthly values, got shape {m.shape}")
    if not 1 <= n <= 11:
        raise ValueError(f"window of {n} months: use 1–11")
    return np.array([m[(s + np.arange(n)) % 12].sum() for s in range(12)])


def season_windows(monthly, n: int = 4) -> dict[str, int]:
    """Start month (0-based) of the driest and of the wettest ``n``-month window. Ties: earliest start."""
    s = window_sums(monthly, n)
    return {"dry": int(np.argmin(s)), "wet": int(np.argmax(s))}


def window_months(start: int, n: int = 4) -> list[int]:
    return [int((start + k) % 12) for k in range(n)]


def window_dates(start: int, n: int, year: int) -> tuple[str, str]:
    """ISO start / end dates of a window for imagery ``year``; a window crossing December starts year − 1."""
    end = start + n - 1
    y0 = year - 1 if end >= 12 else year
    e_month = end % 12
    last = calendar.monthrange(year, e_month + 1)[1]
    return f"{y0}-{start + 1:02d}-01", f"{year}-{e_month + 1:02d}-{last:02d}"


def window_mid(start: int, n: int, year: int) -> list[int]:
    """(day, month 0–11, year) of the middle of a window, for date-aware encoders (OlmoEarth timestamps)."""
    end = start + n - 1
    y0 = year - 1 if end >= 12 else year
    mid = start + (n - 1) / 2
    month = int(mid) % 12
    yr = y0 + int(mid) // 12
    day = 15 if mid == int(mid) else calendar.monthrange(yr, month + 1)[1]
    return [day, month, yr]


def window_label(start: int, n: int = 4) -> str:
    return f"{MONTH_ABBR[start]}–{MONTH_ABBR[(start + n - 1) % 12]}"
