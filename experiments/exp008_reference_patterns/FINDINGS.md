# EXP008 — Patterns in the reference products for the Andes ≥ 1500 m (Colombia, Ecuador, Peru)

Generated from `scripts/exp008_reference_patterns.py` (outputs `data/processed/exp008/`; exported to the paper repo
under `figures/exp008` and `tables/exp008`). Numbers are shares of GLanCE points (not area) unless stated; wetland
results are by polygon area. Every source is analysed on its own; national maps are compared with MCD12Q1 of the
same year. Diagnostic analysis: patterns to carry into the foundation-model / fine-tuning experiments, not an
accuracy assessment. Builds on EXP006 (GLanCE vs national maps) and EXP007 (MODIS C6 rebuild).

## Findings

**F1 — Training data are thin exactly where Andean ecosystems are (Fig. `fig_point_density`, Table `point_density`).**
GLanCE has 102,420 points in the zone, 99 % derived from MapBiomas; STEP (the MODIS training sites) contributes
67 (CO), 79 (EC) and 119 (PE). Colombia is under-sampled at every elevation (75–173 points / 1000 km² below
3500 m vs 140–322 in Ecuador and 204–294 in Peru) and its páramo belt is almost empty: 358 points at
3500–4000 m (37 / 1000 km²) and 14 points at 4000–4500 m (9 / 1000 km²). GLanCE points inside Colombian páramo
ecosystem units are 78 % Trees (median 3186 m): open páramo is barely sampled in Colombia.
*Caption note:* the high Colombian value ≥ 4500 m comes from 13 points over 373 km².

**F2 — "Grassland" in the training data is a structural class with an elevation-dependent meaning
(Fig. `fig_glance_grassland_by_elevation`).** Peru: below ~3000 m GLanCE Grassland points are mostly matorral,
agriculture and deforested Amazon land; at 3500–4000 m mixed puna / páramo-jalca; above 4000 m 80–97 % puna
(both the 2015 land cover and the 2018 ecosystem map, each on its own). Ecuador: above 3000 m 76–98 % páramo.
Colombia: too few Grassland points to say (n ≤ 4 per band) — see F1.

**F3 — No global or Noah-MP product represents páramo, puna, bofedal or pasture as such
(Fig. `fig_ecosystems_vs_products`, Table `groups_vs_products_folded`).** Year-matched MCD12Q1 calls Peruvian puna
94 % grassland and páramo 77 % grassland + 18 % savanna; Ecuadorian páramo (MAATE, 2013) 53 % savanna and 40 %
grassland. The Noah-MP static products disagree with MODIS and with each other:
- WRF/WPS MODIS 30″ (the WPS default) and LIS IGBP-NCEP: Peruvian puna 49–51 % grassland + 36–37 % shrubland;
  páramo ~43 % grassland, ~30 % shrubland, ~25 % forest.
- **National pasture → forest:** WPS MODIS 30″ and LIS IGBP-NCEP put 54–62 % of Colombian (CLC 2018) and
  Ecuadorian (MAATE 2014) pasture points in forest; MCD12Q1 puts 76–91 % of them in savanna / woody savanna.
- UMD (1992–93 AVHRR): ~50 % of páramo and puna as woodland / wooded grassland; USGS GLCC: 10–25 % tundra.

**F4 — Bofedales are sub-pixel and invisible in every gridded product (Fig. `fig_wetlands_size_and_products`,
Table `wetlands_size`).** The INAIGEM inventory has 369,953 bofedal polygons ≥ 1500 m (910,351 ha; median 0.4 ha);
98 % of polygons and 51 % of the area are smaller than one MODIS 500 m pixel (21.5 ha), 74 % of the area smaller
than a 1 km Noah-MP cell. Area-weighted, ≤ 0.1 % of the bofedal area is "wetland" in any gridded product:
MCD12Q1 2021 calls it 95 % grassland; WPS MODIS 30″ and LIS IGBP-NCEP 54–58 % grassland + 37–40 % shrubland; USGS
17 % tundra. Even the 1:100k national maps label only 29 % of the inventoried bofedal area as bofedal (2015 land
cover and 2018 ecosystem map); the rest falls in pajonal de puna units. Same pattern for Colombian páramo wetlands
(1:25k, 41x: 44 % of area in polygons < 21.5 ha; MCD12Q1 85 % grassland) and Ecuadorian wetland ecosystems
(MCD12Q1 2013: 53 % savanna). Only 289 GLanCE points fall inside an inventoried bofedal (286 labelled Grassland).
Ecuador's six Ramsar sites ≥ 1500 m (140,223 ha) are protected complexes, mostly páramo: 0 % wetland in every
gridded product.

**F5 — In the Andes, IGBP Grassland vs Savanna is a tree-cover threshold effect (Fig. `fig_exp007_modis_rebuild`
c).** Rebuilding the MODIS C6 algorithm and changing only how training sites define open / sparse tree cover moves
Ecuadorian páramo from 0 % to 88 % savanna, Peruvian páramo from 5 % to 55 % and Colombian pasture from 0 % to 65 %
(official MCD12Q1 2018: 41 %, 18 %, 91 %). Puna is the most robust (66–94 % grassland in every version).

**F6 — The MODIS rebuild agrees with the official product at 65 % of pixels while the official product agrees with
itself at 96 % year to year (Fig. `fig_exp007_modis_rebuild` a, b).** The gap is methodological (training labels,
priors, smoothing), not noise. LCCS → IGBP rules, which the paper does not print, were read from the product
(47/47 combinations, 100 % of 3.17 million pixels).

**F7 — Andean herbaceous points are unstable in MODIS (Fig. `fig_stability`, Table `stability_national_vs_modis`).**
GLanCE 'no change' Herbaceous points keep one MCD12Q1 class over their segment years only 45 % (CO), 47 % (EC)
and 75 % (PE) of the time, against 88–90 % for Trees. National editions: Ecuador 87 % stable for Herbaceous;
Colombia 28 % — CORINE editions also disagree with each other at 15–21 % of all points (2001→2007, 2011→2018),
so map-method change dominates.

**F8 — Cloud forest is data-starved for optical time series (Fig. `fig_exp007_modis_rebuild` d).** In 2018, pixels
mapped as forest have a median of 10–15 clear NBAR dates of 73 at every elevation, against 60–70 for grassland;
every forest pixel the first rebuild mapped as barren / urban had 0 clear dates.

## For the next experiments
1. Do not use IGBP grassland / savanna, or the Noah-MP default land use, as labels for páramo, puna, bofedal or
   pasture; national ecosystem maps are the better (still interpretive) reference.
2. Tree-cover thresholds split páramo and pasture arbitrarily; encoders should be tested on whether they separate
   these units without relying on a threshold class.
3. Bofedales need a dedicated experiment at ≤ 30 m with the INAIGEM inventory as reference (sub-pixel at 500 m).
4. Colombian high-elevation training data are missing; add points (IDEAM páramo 1:25k, field data) before any
   training that includes Colombia.
5. Cloud-forest slopes need multi-year or SAR features.

## Caveats (keep with every figure)
- National maps are 1:100k (Colombian páramo: 1:25k) cartographic models, not ground truth; Peru's national and
  regional ecosystem maps agree at ~81 % of points.
- Point shares are not area shares; GLanCE points are not a probability sample (99 % MapBiomas-derived).
- Static Noah-MP products have nominal years (USGS / UMD 1992–93, LIS IGBP-NCEP ~2001, WPS MODIS: not documented,
  TODO verify) and are compared with later national maps.
- Ramsar polygons are site boundaries, not wetland cover; MAATE ecosystem year (2013) TODO verify.
- The rebuilt MODIS map is a diagnostic, not a product (see EXP007 deviations).
