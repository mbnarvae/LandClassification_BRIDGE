"""EXP006 follow-up: GLanCE grassland / herbaceous points in the Andes — a rule, or relabel by hand?

Builds on scripts/exp006_glance_andes.py (whose outputs are read, never rewritten). Writes to
data/processed/exp006/herbaceous_analysis/.

Steps:
  terrain      slope and topographic position (TPI ≈1 km, ≈3 km) at every zone point, Copernicus GLO-90
  labels       herbaceous points × detailed national labels (both directions), incl. Ecuador Ramsar sites
  trends       elevation / slope / TPI / latitude by national group for herbaceous and tree points
  rules        shallow decision trees + elevation thresholds, spatially cross-validated (1° blocks)
  transitions  'no change' points that change in the national maps: how many, which changes, persistent vs
               reverting, for páramo, grassland and forest
  figures

python scripts/exp006_herbaceous_analysis.py all
"""

from __future__ import annotations

import argparse
import importlib.util
import time

import numpy as np

from bridge_lc.config import REPO_ROOT


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X6 = _load("exp006", "scripts/exp006_glance_andes.py")
E3 = X6.E3
COUNTRY = {"COL": "Colombia", "ECU": "Ecuador", "PER": "Peru"}


def adir(cfg: dict):
    d = cfg["out"] / "herbaceous_analysis"
    d.mkdir(exist_ok=True)
    (d / "figures").mkdir(exist_ok=True)
    return d


# --------------------------------------------------------------------------- terrain
def tile_terrain(z: np.ndarray, transform, lat_c: float) -> dict:
    """Slope (°) and TPI (m) for one EPSG:4326 DEM tile (pixel size in metres at the tile latitude)."""
    from scipy.ndimage import uniform_filter

    dy = abs(transform.e) * 111_320.0
    dx = abs(transform.a) * 111_320.0 * np.cos(np.deg2rad(lat_c))
    zf = np.where(np.isfinite(z), z, np.nanmean(z) if np.isfinite(z).any() else 0.0)
    gy, gx = np.gradient(zf, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    tpi1 = zf - uniform_filter(zf, size=11, mode="nearest")  # ≈ 1 km window at 90 m
    tpi3 = zf - uniform_filter(zf, size=33, mode="nearest")  # ≈ 3 km
    return {"slope_deg": slope, "tpi_1km": tpi1, "tpi_3km": tpi3}


def step_terrain(cfg: dict) -> None:
    import pandas as pd
    import planetary_computer
    import rasterio

    path = adir(cfg) / "points_terrain.parquet"
    if path.exists():
        print("terrain exists, skipping")
        return
    g = pd.read_parquet(X6.out(cfg, "points_groups.parquet"), columns=["lon", "lat"])
    lon, lat = g.lon.to_numpy(), g.lat.to_numpy()
    res = {k: np.full(len(g), np.nan, "float32") for k in ("slope_deg", "tpi_1km", "tpi_3km")}
    todo = np.ones(len(g), bool)
    t0 = time.time()
    items = X6.dem_items(cfg, cfg["glance_bbox"])
    n_tiles = 0
    for it in items:
        x0, y0, x1, y1 = it["bbox"]
        m = todo & (lon >= x0) & (lon < x1) & (lat > y0) & (lat <= y1)
        if not m.any():
            continue
        with rasterio.open(planetary_computer.sign(it["href"])) as src:
            z = src.read(1).astype("float32")
            if src.nodata is not None:
                z[z == src.nodata] = np.nan
            t = tile_terrain(z, src.transform, (y0 + y1) / 2)
            rows, cols = rasterio.transform.rowcol(src.transform, lon[m], lat[m])
        rows = np.clip(np.asarray(rows), 0, z.shape[0] - 1)
        cols = np.clip(np.asarray(cols), 0, z.shape[1] - 1)
        for k in res:
            res[k][m] = t[k][rows, cols]
        todo &= ~m
        n_tiles += 1
        if n_tiles % 25 == 0:
            print(f"  {n_tiles} tiles, {int((~todo).sum())} points, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(res, index=g.index).to_parquet(path)
    print(f"terrain for {int((~todo).sum())} points from {n_tiles} tiles in {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------- shared
FOCUS8 = {  # national groups folded for the rule search (8 classes)
    "paramo": "Páramo / jalca",
    "puna": "Puna",
    "wetland": "Wetland / bofedal",
    "pasture": "Pasture",
    "agriculture": "Agriculture",
    "herbaceous_other": "Other natural (herb / shrub / secondary)",
    "shrubland": "Other natural (herb / shrub / secondary)",
    "secondary": "Other natural (herb / shrub / secondary)",
    "forest": "Forest / plantation",
    "plantation": "Forest / plantation",
    "dry_forest": "Forest / plantation",
    "bare": "Other (bare, snow, water, urban)",
    "snow_ice": "Other (bare, snow, water, urban)",
    "water": "Other (bare, snow, water, urban)",
    "urban": "Other (bare, snow, water, urban)",
}
ORDER8 = list(dict.fromkeys(FOCUS8.values()))


def glance_sub(df):
    """GLanCE herbaceous sub-class: level 2 where present, otherwise 'Herbaceous (no level 2)'."""
    return np.where(df.l2.eq("(none)"), df.l1 + " (no level 2)", df.l2)


def clc_names(g) -> dict:
    """CLC 3-digit code → name, from the label fields of every Colombian edition."""
    import re

    names = {}
    for c in g.columns:
        if c.startswith("lc") and c.endswith("_label"):
            for lab in g[c].dropna().unique():
                m = re.match(r"^([\d.]+)\s*(.*)$", lab)
                if m and m.group(2):
                    digits = re.sub(r"\D", "", m.group(1))
                    if len(digits) == 3:
                        names.setdefault(digits, m.group(2).title())
    return names


def load_points(cfg: dict):
    import pandas as pd

    g = pd.read_parquet(X6.out(cfg, "points_groups.parquet"))
    t = adir(cfg) / "points_terrain.parquet"
    if t.exists():
        g = g.join(pd.read_parquet(t))
    g["glance"] = glance_sub(g)
    g["nat8"] = g.grp_nat.map(FOCUS8)
    return g


def detailed_labels(g, names: dict):
    """Detailed national land-cover label (comparison edition) and ecosystem label per point."""
    import pandas as pd

    lc = pd.Series(index=g.index, dtype=object)
    e = g.country == "ECU"
    lc[e] = g.loc[e, "lc2014_l2"].replace("", None)
    c = g.country == "COL"
    lc[c] = g.loc[c, "lc2018_l3"].map(
        lambda k: f"{k} {names.get(k, '')}".strip() if isinstance(k, str) else None
    )
    eco = g.get("eco_maate_ecosistemas", pd.Series(index=g.index, dtype=object)).copy()
    for col in ("eco_ideam_eco_2024", "eco_per"):
        if col in g:
            eco = eco.fillna(g[col])
    return lc, eco


# --------------------------------------------------------------------------- labels
def step_labels(cfg: dict) -> None:
    import pandas as pd

    d = adir(cfg)
    g = load_points(cfg)
    g = g[~g.Change]
    names = clc_names(g)
    g["lc_label"], g["eco_label"] = detailed_labels(g, names)
    herb = g[g.l1 == "Herbaceous"]
    # (a) GLanCE herbaceous → detailed national labels
    rows = []
    for (cn, sub), x in herb.groupby(["country", "glance"]):
        for kind in ("lc_label", "eco_label"):
            vc = x[kind].fillna("(no map)").value_counts()
            for lab, n in vc.head(20).items():
                rows.append(
                    {
                        "country": cn,
                        "glance": sub,
                        "map": kind[:-6],
                        "national_label": lab,
                        "n": int(n),
                        "share": round(n / len(x), 4),
                        "n_glance": len(x),
                    }
                )
    pd.DataFrame(rows).to_csv(d / "glance_herbaceous_to_national_labels.csv", index=False)
    # (b) national herbaceous-type units → GLanCE classes (all GLanCE classes, not only herbaceous)
    herb_words = (
        "HERBAZAL",
        "PAJONAL",
        "PARAMO",
        "JALCA",
        "BOFEDAL",
        "PUNA",
        "TURBERA",
        "PASTIZAL",
        "PASTOS",
        "HERBACEA",
        "HERBAEAS",
    )
    units = []
    for kind in ("lc_label", "eco_label"):
        lab = g[kind].fillna("").str.upper()
        is_herb = lab.map(lambda v: any(w in v for w in herb_words))
        if kind == "lc_label":
            is_herb |= g.lc_label.fillna("").str.match(r"^(231|232|233|321)\b")
        x = g[is_herb]
        t = pd.crosstab([x.country, x[kind]], x.glance)
        t["n"] = t.sum(1)
        t = t[t.n >= 15]
        share = t.drop(columns="n").div(t.n, axis=0).round(3)
        share["n"] = t.n
        share["map"] = kind[:-6]
        units.append(share.reset_index().rename(columns={kind: "national_label"}))
    units = pd.concat(units, ignore_index=True).fillna(0)
    units.to_csv(d / "national_herbaceous_units_to_glance.csv", index=False)
    # (c) Ramsar sites (Ecuador)
    ec = g[g.country == "ECU"].assign(in_ramsar=lambda x: x.ramsar.notna())
    ram = pd.crosstab([ec.in_ramsar, ec.glance], ec.grp_nat.fillna("(no map)"), margins=True)
    ram.to_csv(d / "ramsar_ecuador_glance_vs_national.csv")
    by_site = pd.crosstab(ec.ramsar.dropna(), ec.loc[ec.ramsar.notna(), "glance"])
    by_site.to_csv(d / "ramsar_ecuador_by_site.csv")
    with pd.option_context("display.width", 220, "display.max_rows", 120, "display.max_colwidth", 70):
        a = pd.DataFrame(rows)
        for (cn, sub), x in a[a["map"] == "lc"].groupby(["country", "glance"]):
            print(f"\n[{cn}] GLanCE {sub} (n={x.n_glance.iloc[0]:,}) → national land cover, top 6")
            print(x.head(6)[["national_label", "n", "share"]].to_string(index=False))
        print(
            "\nNational herbaceous-type units → GLanCE class shares (n ≥ 15)\n",
            units.sort_values(["country", "n"], ascending=[True, False]).to_string(index=False),
        )
        print("\nEcuador Ramsar sites: GLanCE class by site\n", by_site)
        print("\nEcuador: inside vs outside Ramsar sites\n", ram)


# --------------------------------------------------------------------------- trends
def step_trends(cfg: dict) -> None:
    import pandas as pd

    d = adir(cfg)
    g = load_points(cfg)
    g = g[~g.Change & g.nat8.notna()]
    feats = ["elev_m", "slope_deg", "tpi_1km", "tpi_3km", "lat"]
    out = []
    for subset, x in (("herbaceous", g[g.l1 == "Herbaceous"]), ("trees", g[g.l1 == "Trees"])):
        q = x.groupby(["country", "nat8"])[feats].quantile([0.1, 0.5, 0.9]).unstack()
        q.columns = [f"{f}_p{int(p * 100)}" for f, p in q.columns]
        q["n"] = x.groupby(["country", "nat8"]).size()
        q["subset"] = subset
        out.append(q.reset_index())
    t = pd.concat(out, ignore_index=True)
    t.to_csv(d / "trends_by_national_group.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        cols = [
            "subset",
            "country",
            "nat8",
            "n",
            "elev_m_p10",
            "elev_m_p50",
            "elev_m_p90",
            "slope_deg_p50",
            "tpi_1km_p50",
            "lat_p50",
        ]
        print(t[t.n >= 20][cols].round(1).to_string(index=False))


# --------------------------------------------------------------------------- rules
def spatial_folds(lon, lat, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold id per point from 1° blocks (blocks shuffled into k folds)."""
    blocks = np.floor(lon).astype(int) * 1000 + np.floor(lat).astype(int)
    ub = np.unique(blocks)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(ub, rng.permutation(len(ub)) % k, strict=True))
    return np.array([fold_of[b] for b in blocks])


def cv_tree(X, y, folds, depth: int, leaf: int, balanced: bool):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.tree import DecisionTreeClassifier

    pred = np.empty(len(y), object)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        m = DecisionTreeClassifier(
            max_depth=depth,
            min_samples_leaf=leaf,
            random_state=0,
            class_weight="balanced" if balanced else None,
        ).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    full = DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=leaf, random_state=0, class_weight="balanced" if balanced else None
    ).fit(X, y)
    return (
        {
            "accuracy": float(np.mean(pred == y)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
        },
        full,
        pred,
    )


def best_threshold(x, y_pos, folds):
    """Elevation threshold (x ≥ t → positive) from training folds, scored on held-out folds."""
    pred = np.zeros(len(x), bool)
    ts = []
    grid = np.quantile(x, np.linspace(0.02, 0.98, 97))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        ba = [
            ((x[tr] >= t) & y_pos[tr]).sum() / max(y_pos[tr].sum(), 1) / 2
            + ((x[tr] < t) & ~y_pos[tr]).sum() / max((~y_pos[tr]).sum(), 1) / 2
            for t in grid
        ]
        t = grid[int(np.argmax(ba))]
        ts.append(t)
        pred[te] = x[te] >= t
    ba = ((pred & y_pos).sum() / max(y_pos.sum(), 1) + (~pred & ~y_pos).sum() / max((~y_pos).sum(), 1)) / 2
    return float(np.median(ts)), float(ba), float(np.min(ts)), float(np.max(ts))


def step_rules(cfg: dict) -> None:
    import pandas as pd
    from sklearn.tree import export_text

    d = adir(cfg)
    g = load_points(cfg)
    g = g[~g.Change & (g.l1 == "Herbaceous") & g.nat8.notna() & g.slope_deg.notna()].copy()
    g["is_grassland_l2"] = (g.l2 == "Grassland").astype(int)
    feats = ["elev_m", "slope_deg", "tpi_1km", "tpi_3km", "lat", "is_grassland_l2"]
    report, rules_txt, rows = [], [], []
    natural = {"Páramo / jalca", "Puna", "Wetland / bofedal", "Other natural (herb / shrub / secondary)"}
    anthropic = {"Pasture", "Agriculture"}
    for cn in ("ECU", "COL", "PER", "ALL"):
        x = g if cn == "ALL" else g[g.country == cn]
        if len(x) < 200:
            continue
        folds = spatial_folds(x.lon.to_numpy(), x.lat.to_numpy())
        X = x[feats].to_numpy(float)
        y = x.nat8.to_numpy()
        maj = pd.Series(y).value_counts(normalize=True).iloc[0]
        # (1) multi-class shallow trees
        for depth in (2, 3, 4):
            for balanced in (False, True):
                m, full, _ = cv_tree(X, y, folds, depth, max(50, len(x) // 200), balanced)
                rows.append(
                    {
                        "country": cn,
                        "task": "8 national groups",
                        "model": f"tree d{depth}" + (" balanced" if balanced else ""),
                        "n": len(x),
                        **m,
                        "majority_share": maj,
                    }
                )
                if depth == 3 and not balanced:
                    rules_txt.append(
                        f"## {cn}: 8 national groups, depth 3 (n={len(x):,})\n"
                        + export_text(full, feature_names=feats, max_depth=3, decimals=0)
                    )
        # (2) natural high-Andean herbaceous vs anthropic (pasture + agriculture)
        sub = x[x.nat8.isin(natural | anthropic)]
        if len(sub) >= 200:
            f2 = spatial_folds(sub.lon.to_numpy(), sub.lat.to_numpy())
            ypos = sub.nat8.isin(natural).to_numpy()
            t, ba, tmin, tmax = best_threshold(sub.elev_m.to_numpy(), ypos, f2)
            rows.append(
                {
                    "country": cn,
                    "task": "natural vs pasture/agri",
                    "model": f"elevation ≥ {t:.0f} m (folds {tmin:.0f}–{tmax:.0f})",
                    "n": len(sub),
                    "balanced_accuracy": ba,
                    "majority_share": max(ypos.mean(), 1 - ypos.mean()),
                }
            )
            yb = np.where(ypos, "natural", "pasture/agri")
            m, full, _ = cv_tree(sub[feats].to_numpy(float), yb, f2, 2, max(50, len(sub) // 200), True)
            rows.append(
                {
                    "country": cn,
                    "task": "natural vs pasture/agri",
                    "model": "tree d2 balanced",
                    "n": len(sub),
                    **m,
                    "majority_share": max(ypos.mean(), 1 - ypos.mean()),
                }
            )
            rules_txt.append(
                f"## {cn}: natural vs pasture/agri, depth 2 (n={len(sub):,})\n"
                + export_text(full, feature_names=feats, decimals=0)
            )
        # (3) wetland vs páramo / puna (terrain only)
        sub = x[x.nat8.isin({"Wetland / bofedal", "Páramo / jalca", "Puna"})]
        nw = int((sub.nat8 == "Wetland / bofedal").sum())
        if nw >= 20:
            f3 = spatial_folds(sub.lon.to_numpy(), sub.lat.to_numpy())
            yb = np.where(sub.nat8 == "Wetland / bofedal", "wetland", "páramo/puna")
            m, full, _ = cv_tree(
                sub[["slope_deg", "tpi_1km", "tpi_3km", "elev_m"]].to_numpy(float), yb, f3, 2, 10, True
            )
            rows.append(
                {
                    "country": cn,
                    "task": "wetland vs páramo/puna",
                    "model": "tree d2 balanced (terrain)",
                    "n": len(sub),
                    "n_wetland": nw,
                    **m,
                    "majority_share": 1 - nw / len(sub),
                }
            )
            rules_txt.append(
                f"## {cn}: wetland vs páramo/puna, terrain, depth 2 (n={len(sub):,}, wetland {nw})\n"
                + export_text(full, feature_names=["slope_deg", "tpi_1km", "tpi_3km", "elev_m"], decimals=1)
            )
        else:
            report.append(f"{cn}: only {nw} wetland points among herbaceous — no wetland rule can be tested")
    res = pd.DataFrame(rows)
    res.to_csv(d / "rule_search.csv", index=False)
    (d / "rules_trees.txt").write_text("\n\n".join(rules_txt))
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(res.round(3).to_string(index=False))
    print("\n".join(report))
    print("\n" + "\n\n".join(r for r in rules_txt if "natural vs" in r or "wetland vs" in r))


# --------------------------------------------------------------------------- transitions
BROAD = {  # coarse land-use level: is the change a real change of land use?
    "paramo": "natural non-forest",
    "puna": "natural non-forest",
    "wetland": "natural non-forest",
    "herbaceous_other": "natural non-forest",
    "shrubland": "natural non-forest",
    "secondary": "natural non-forest",
    "shrub/herb": "natural non-forest",
    "pasture": "agricultural",
    "agriculture": "agricultural",
    "forest": "forest / plantation",
    "plantation": "forest / plantation",
    "dry_forest": "forest / plantation",
    "urban": "other",
    "bare": "other",
    "snow_ice": "other",
    "water": "other",
}


def run_pattern(seq: list) -> str:
    runs = [v for i, v in enumerate(seq) if i == 0 or v != seq[i - 1]]
    if len(runs) <= 1:
        return "stable"
    if runs[0] == runs[-1]:
        return "reverting"  # A → B → A: most likely map noise
    if len(set(runs)) == len(runs):
        return "persistent"  # A → B (→ C), never back
    return "mixed"


def step_transitions(cfg: dict) -> None:
    import pandas as pd

    d = adir(cfg)
    G = X6.load_groups(cfg)
    g = load_points(cfg)
    names = clc_names(g)
    ecu_grp = {v["stab"]: v["group"] for v in G["ecu_land_cover"].values()}
    ecu_grp.update({"shrub_herb": "shrub/herb", "agriculture": "agriculture"})
    rows = []
    for cn in ("ECU", "COL"):
        years = [e["year"] for e in cfg["land_cover"][cn]]
        x = g[(g.country == cn) & ~g.Change]
        for i, r in x.iterrows():
            seq = [
                r[f"stab_{y}"]
                for y in years
                if r.Start_Year <= y <= r.End_Year and isinstance(r[f"stab_{y}"], str)
            ]
            if len(seq) < 2:
                continue
            if cn == "COL":
                lab = [f"{c} {names.get(c, '')}".strip() for c in seq]
                grp = [X6.clc_group(c, G["col_clc"]) or "no class" for c in seq]
            else:
                lab = seq
                grp = [ecu_grp.get(c, c) for c in seq]
            broad = [BROAD.get(c, "other") for c in grp]
            rows.append(
                {
                    "idx": i,
                    "country": cn,
                    "glance": r.glance,
                    "n_editions": len(seq),
                    "pattern_broad": run_pattern(broad),
                    "first_broad": broad[0],
                    "last_broad": broad[-1],
                    "first": lab[0],
                    "last": lab[-1],
                    "pattern": run_pattern(lab),
                    "pattern_group": run_pattern(grp),
                    "first_group": grp[0],
                    "last_group": grp[-1],
                    "sequence": " → ".join(lab),
                    "elev_m": r.elev_m,
                    "nat_group": r.grp_nat,
                }
            )
    t = pd.DataFrame(rows).set_index("idx")
    t.to_parquet(d / "transitions_points.parquet")
    # focus sets: by GLanCE class and by national first class (páramo, grassland, forest)
    focus = {
        "GLanCE Grassland": t.glance.eq("Grassland"),
        "GLanCE Herbaceous (no level 2)": t.glance.eq("Herbaceous (no level 2)"),
        "GLanCE Trees": t.glance.str.startswith("Trees") | t.glance.isin(["Evergreen", "Deciduous", "Mixed"]),
        "National páramo (first edition)": t.first_group.eq("paramo"),
        "National natural herbazal, CLC 321 (first)": t["first"].str.startswith("321"),
        "National pasture (first)": t.first_group.eq("pasture"),
        "National forest (first)": t.first_group.eq("forest"),
    }
    summ, top = [], []
    for cn in ("ECU", "COL"):
        tc = t[t.country == cn]
        for name, m in focus.items():
            x = tc[m.reindex(tc.index, fill_value=False)]
            if len(x) < 10:
                continue
            pc = x.pattern.value_counts(normalize=True)
            pg = x.pattern_group.value_counts(normalize=True)
            summ.append(
                {
                    "country": cn,
                    "focus": name,
                    "n": len(x),
                    "median_editions": x.n_editions.median(),
                    "changed_class": 1 - pc.get("stable", 0),
                    "persistent": pc.get("persistent", 0),
                    "reverting": pc.get("reverting", 0),
                    "mixed": pc.get("mixed", 0),
                    "changed_group": 1 - pg.get("stable", 0),
                    "persistent_group": pg.get("persistent", 0),
                    "changed_broad": 1 - x.pattern_broad.eq("stable").mean(),
                    "persistent_broad": x.pattern_broad.eq("persistent").mean(),
                }
            )
            bt = x[x.pattern_broad == "persistent"].groupby(["first_broad", "last_broad"]).size()
            for (a, b), n in bt.sort_values(ascending=False).head(4).items():
                top.append(
                    {
                        "country": cn,
                        "focus": name,
                        "kind": "persistent broad first → last",
                        "from": a,
                        "to": b,
                        "n": int(n),
                        "share_of_focus": n / len(x),
                    }
                )
            ch = x[x.pattern == "persistent"]
            for (a, b), n in (
                ch.groupby(["first", "last"]).size().sort_values(ascending=False).head(8).items()
            ):
                top.append(
                    {
                        "country": cn,
                        "focus": name,
                        "kind": "persistent first → last",
                        "from": a,
                        "to": b,
                        "n": int(n),
                        "share_of_focus": n / len(x),
                    }
                )
            rv = x[x.pattern == "reverting"]
            mids = rv.sequence.map(lambda q: next((v for v in q.split(" → ") if v != q.split(" → ")[0]), ""))
            for (a, b), n in (
                pd.DataFrame({"a": rv["first"], "b": mids})
                .groupby(["a", "b"])
                .size()
                .sort_values(ascending=False)
                .head(5)
                .items()
            ):
                top.append(
                    {
                        "country": cn,
                        "focus": name,
                        "kind": "reverting first → excursion",
                        "from": a,
                        "to": b,
                        "n": int(n),
                        "share_of_focus": n / len(x),
                    }
                )
    summ = pd.DataFrame(summ)
    top = pd.DataFrame(top)
    summ.to_csv(d / "transitions_summary.csv", index=False)
    top.to_csv(d / "transitions_top.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.max_colwidth", 60):
        print(
            "GLanCE 'no change' points: share whose national class changes within the segment\n"
            "(class = harmonised class / CLC level 3; group = semantic group)\n",
            summ.round(3).to_string(index=False),
        )
        print("\nMost common changes\n", top.round(3).to_string(index=False))


# --------------------------------------------------------------------------- figures
def step_figures(cfg: dict) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    d = adir(cfg)
    fdir = d / "figures"
    PAL, INK, MUTED = E3.PALETTE, E3.INK, E3.MUTED
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    col8 = dict(zip(ORDER8, [PAL[2], PAL[3], PAL[0], PAL[1], PAL[4], PAL[6], PAL[5], "#8a8984"], strict=True))

    # 1. 'no change' points that change in the national maps
    s = pd.read_csv(d / "transitions_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1]})
    for ax, cn in zip(axes, ("ECU", "COL"), strict=True):
        x = s[s.country == cn].reset_index(drop=True)
        y = np.arange(len(x))
        left = np.zeros(len(x))
        for col, lab, c in (
            ("persistent", "persistent (A → B)", PAL[1]),
            ("reverting", "reverting (A → B → A)", PAL[3]),
            ("mixed", "mixed", "#8a8984"),
        ):
            ax.barh(y, x[col], left=left, color=c, height=0.62, label=lab, edgecolor="white", lw=1)
            left += x[col].to_numpy()
        ax.scatter(
            x.persistent_broad,
            y,
            marker="D",
            s=40,
            color=INK,
            zorder=3,
            label="persistent change of land use (natural / agricultural / forest / other)",
        )
        for yi, v in zip(y, x.changed_class, strict=True):
            ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y, [f"{f} (n={n:,})" for f, n in zip(x.focus, x.n, strict=True)], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 0.85)
        lvl = "harmonised class" if cn == "ECU" else "CLC level 3"
        ax.set_xlabel(f"share of GLanCE 'no change' points whose national class changes ({lvl})")
        eds = "2000–2022, 7 editions" if cn == "ECU" else "2001–2018, 4 editions"
        ax.set_title(f"{COUNTRY[cn]} ({eds})", loc="left", fontsize=11)
        ax.grid(axis="x", color="#ecebe8")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0.01, 0.0), fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(fdir / "transitions_no_change_points.png", dpi=130)
    plt.close(fig)

    # 2. national herbaceous-type units → GLanCE classes
    u = pd.read_csv(d / "national_herbaceous_units_to_glance.csv")
    gcols = [
        c
        for c in (
            "Grassland",
            "Herbaceous (no level 2)",
            "Agriculture",
            "Shrub",
            "Trees (no level 2)",
            "Water",
            "Rock",
            "Soil",
            "Barren (no level 2)",
        )
        if c in u
    ]
    u = u.sort_values(["country", "n"], ascending=[True, False])
    u = u[u.n >= 30].reset_index(drop=True)
    mat = u[gcols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(13, 0.36 * len(u) + 2))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        if v >= 0.01:
            ax.text(
                j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else INK
            )
    lab = [
        f"{COUNTRY[c][:3]} · {lbl.title()[:62]} ({'eco' if m == 'eco' else 'land cover'}, n={n:,})"
        for c, lbl, m, n in zip(u.country, u.national_label, u["map"], u.n, strict=True)
    ]
    ax.set_yticks(range(len(u)), lab, fontsize=8)
    ax.set_xticks(
        range(len(gcols)), [c.replace(" (no level 2)", "\n(no level 2)") for c in gcols], fontsize=8.5
    )
    ax.xaxis.tick_top()
    ax.set_title(
        "Which GLanCE class falls in each national herbaceous-type unit (row shares, no-change points)",
        loc="left",
        fontsize=11,
        pad=34,
    )
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(fdir / "national_units_to_glance.png", dpi=130)
    plt.close(fig)

    # 3. elevation / slope / TPI by national group for GLanCE herbaceous points
    g = load_points(cfg)
    g = g[~g.Change & g.nat8.notna()]
    for subset, x0 in (("herbaceous", g[g.l1 == "Herbaceous"]), ("trees", g[g.l1 == "Trees"])):
        if "slope_deg" not in x0:
            break
        fig, axes = plt.subplots(3, 3, figsize=(17, 11))
        for j, cn in enumerate(("COL", "ECU", "PER")):
            x = x0[x0.country == cn]
            grs = [k for k in ORDER8 if (x.nat8 == k).sum() >= 15]
            for i, (var, lab) in enumerate(
                (
                    ("elev_m", "elevation (m)"),
                    ("slope_deg", "slope (°)"),
                    ("tpi_1km", "topographic position, 1 km (m)"),
                )
            ):
                ax = axes[i, j]
                data = [x.loc[x.nat8 == k, var].dropna().to_numpy() for k in grs]
                bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False)
                for patch, k in zip(bp["boxes"], grs, strict=True):
                    patch.set_facecolor(col8[k])
                    patch.set_edgecolor("white")
                for med in bp["medians"]:
                    med.set_color(INK)
                ax.set_yticks(
                    range(1, len(grs) + 1), [f"{k[:24]} ({(x.nat8 == k).sum():,})" for k in grs], fontsize=7.5
                )
                ax.invert_yaxis()
                ax.set_xlabel(lab)
                if var == "tpi_1km":
                    ax.axvline(0, color=MUTED, lw=0.8, ls=":")
                if i == 0:
                    ax.set_title(
                        f"{COUNTRY[cn]}: GLanCE {subset} points by national group", loc="left", fontsize=10.5
                    )
        fig.tight_layout()
        fig.savefig(fdir / f"terrain_by_national_group_{subset}.png", dpi=120)
        plt.close(fig)

    # 4. elevation distributions (density) of herbaceous points by national group
    herb = g[g.l1 == "Herbaceous"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), sharey=False)
    bins = np.arange(1500, 5600, 100)
    for ax, cn in zip(axes, ("COL", "ECU", "PER"), strict=True):
        x = herb[herb.country == cn]
        for k in ORDER8:
            v = x.loc[x.nat8 == k, "elev_m"].dropna()
            if len(v) < 30:
                continue
            h, _ = np.histogram(v, bins, density=True)
            ax.plot(bins[:-1] + 50, h, color=col8[k], lw=2, label=f"{k} ({len(v):,})")
        ax.set_xlabel("elevation (m)")
        ax.set_title(f"{COUNTRY[cn]}: GLanCE herbaceous points", loc="left", fontsize=10.5)
        ax.legend(frameon=False, fontsize=7.5)
        ax.set_yticks([])
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(fdir / "elevation_density_herbaceous.png", dpi=130)
    plt.close(fig)

    # 5. rule search: spatially cross-validated balanced accuracy vs majority baseline
    r = d / "rule_search.csv"
    if r.exists():
        r = pd.read_csv(r)
        tasks = ["natural vs pasture/agri", "8 national groups", "wetland vs páramo/puna"]
        fig, axes = plt.subplots(1, len(tasks), figsize=(18, 4.8))
        for ax, task in zip(axes, tasks, strict=True):
            x = r[r.task == task].reset_index(drop=True)
            if not len(x):
                ax.set_axis_off()
                continue
            y = np.arange(len(x))
            ax.barh(y, x.balanced_accuracy, color=PAL[0], height=0.6)
            for yi, v in zip(y, x.balanced_accuracy, strict=True):
                ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8)
            ax.axvline(0.85, color=PAL[1], ls="--", lw=1)
            ax.set_yticks(y, [f"{c} · {m}" for c, m in zip(x.country, x.model, strict=True)], fontsize=7.5)
            ax.invert_yaxis()
            ax.set_xlim(0, 1.05)
            ax.set_xlabel("balanced accuracy (spatial 5-fold CV, 1° blocks)")
            ax.set_title(task, loc="left", fontsize=10.5)
        fig.legend(
            handles=[
                Patch(color=PAL[0], label="rule"),
                Line2D([], [], color=PAL[1], ls="--", label="0.85: usable as an automatic rule"),
            ],
            frameon=False,
            ncol=2,
            loc="lower left",
            bbox_to_anchor=(0.01, 0.0),
        )
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(fdir / "rule_search.png", dpi=130)
        plt.close(fig)
    print(f"Figures in {fdir}")


STEPS = ["terrain", "labels", "trends", "rules", "transitions", "figures"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    args = ap.parse_args()
    cfg = X6.load_cfg()
    for s in STEPS:
        if args.step in (s, "all"):
            print(f"=== {s}", flush=True)
            globals()[f"step_{s}"](cfg)


if __name__ == "__main__":
    main()
