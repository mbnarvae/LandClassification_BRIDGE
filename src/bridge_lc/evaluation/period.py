"""Period context for frozen-feature comparisons: a reference is compared with imagery of year Y only if the
year it represents is within the gap allowed for its kind (land cover changes fast, ecosystem units slowly,
field observations describe one date). Pure numpy / pandas; config structure as EXP009 ``period``.
"""

from __future__ import annotations

import numpy as np


def _source_year(src: dict, country: np.ndarray) -> np.ndarray:
    y = src["year"]
    if isinstance(y, dict):
        return np.array([y.get(c, np.nan) if isinstance(c, str) else np.nan for c in country], float)
    return np.full(len(country), float(y))


def reference_years(
    target: str,
    country,
    sources: dict,
    targets: dict,
    grp_nat=None,
    grp_lc=None,
    grp_eco=None,
    imagery_year: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(year, kind) per row for reference column ``target``.

    ``targets[target]`` names a source, or 'composite' for the combined national class (EXP006 grp_nat). A
    composite label is supported by every source that gives the same class: the land-cover map (grp_nat ==
    grp_lc), the ecosystem map (grp_nat == grp_eco), the overlays (Colombia páramo 1:25k for páramo / wetland,
    Peru bofedal inventory for wetland). Its year is that of the supporting source closest to
    ``imagery_year`` (e.g. Peru puna: land cover 2015 and ecosystems 2018 agree → 2018); labels no source
    gives directly are attributed to land cover."""
    country = np.asarray(country, dtype=object)
    n = len(country)
    name = targets.get(target)
    if name is None:
        return np.full(n, np.nan), np.full(n, "", dtype=object)
    if name != "composite":
        src = sources[name]
        return _source_year(src, country), np.full(n, src["kind"], dtype=object)
    nat = np.asarray(grp_nat, dtype=object)
    lc = np.asarray(grp_lc, dtype=object)
    eco = np.asarray(grp_eco, dtype=object)
    has = np.array([isinstance(v, str) and v != "" for v in nat])
    support = [("land_cover", has & (nat == lc)), ("ecosystem", has & (nat == eco))]
    if "col_paramo_25k" in sources:
        support.append(("col_paramo_25k", has & (country == "COL") & np.isin(nat, ["paramo", "wetland"])))
    if "bofedal_inventory" in sources:
        support.append(("bofedal_inventory", has & (country == "PER") & (nat == "wetland")))
    year = np.full(n, np.nan)
    kind = np.full(n, "", dtype=object)
    best = np.full(n, np.inf)
    for src_name, mask in support:
        src = sources[src_name]
        y = _source_year(src, country)
        dist = np.abs(y - imagery_year) if imagery_year is not None else np.zeros(n)
        take = mask & np.isfinite(y) & (dist < best)
        year[take], kind[take], best[take] = y[take], src["kind"], dist[take]
    rest = has & np.isnan(year)  # labels no source gives directly: land cover
    year[rest] = _source_year(sources["land_cover"], country)[rest]
    kind[rest] = sources["land_cover"]["kind"]
    return year, kind


def in_period(years: np.ndarray, kinds: np.ndarray, imagery_year: int, max_gap: dict) -> np.ndarray:
    """True where |year − imagery_year| ≤ the gap allowed for the row's kind (unknown year → False)."""
    years = np.asarray(years, float)
    gap = np.array([max_gap.get(k, -1) for k in kinds], float)
    return np.isfinite(years) & (np.abs(years - imagery_year) <= gap)


def interval_contains(start, end, year: int) -> np.ndarray:
    """Point labels valid over [start, end] (e.g. GLanCE segments): True if the interval contains ``year``."""
    return (np.asarray(start, float) <= year) & (np.asarray(end, float) >= year)
