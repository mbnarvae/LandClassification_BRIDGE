# Experiment log

Human-readable summary of experiments (manual and autoresearch). Newest first.
Per-run numbers live in `autoresearch/results.tsv`; keep this file to conclusions and decisions.

## 2026-11-28 — exp007b_modis_c6_faithful: run 2, closer to the paper (diagnostic, not yet reviewed)
- Run 1 kept as it was (git tag `exp007-r1`, outputs in `data/processed/exp007`). Run 2 config:
  `experiments/exp007b_modis_c6_faithful/experiment.yaml`; outputs `data/processed/exp007b`.
- Changes vs run 1: 2001–2020 instead of 2016–2020; weighted Whittaker over a 3-year window (λ = 1);
  QA mask in training and zone; per-year training rows; priors (land type + MOD44W, land use / wetland
  windows, WorldClim leaf type, VCF canopy, GHSL urban + C6 2001 urban base); HMM matrix as in BU-LCSC
  mtlchmm (p = 0.1).
- Numbers (LC_Type1, vs official): agreement 0.661 no prior / 0.704 priors (run 1: 0.654). Year-to-year
  stability 0.979 / 0.988 (official 0.953). 2018 area: cropland 0.9 % with priors (5.6 % without; official
  1.1 %), urban 0.7 % (2.3 % without; official 0.6 %). Savanna + woody savanna still ≈ 0 % (official 19.7 %),
  as in run 1 without VCF tree labels.
- Training-row CV (100 trees): stack3 ≥ per_year ≥ mean3 on every node; largest gaps leaf_phenology
  0.598 / 0.607 / 0.618 and land_use_grass 0.823 / 0.831 / 0.839.
- Glaciers (WorldCover 2020, recall at ≥ 50 % snow): official 0.435, run 1 0.276, run 2 no prior 0.018,
  run 2 priors 0.002. Pre-HMM P(snow) at glacier pixels 0.13 (run 1 0.29). Test with run-2 zone features:
  run-1 training set-up (3-year means, 2016–2020, 27 snow rows) → 38 % of glacier pixels snow; per-year or
  2001–2020 rows → 5–9 %. Same 9 STEP snow sites in both runs: run 1's glacier result depends on that set-up,
  and no reading of the paper fixes it with 9 sites.
- Figures: `scripts/fig_exp007_maps.py --config experiments/exp007b_modis_c6_faithful/experiment.yaml`.

## 2026-11-21 — exp008_reference_patterns: paper figures and tables (diagnostic)
- Every source on its own (no overrides between maps), national maps compared with MCD12Q1 of the same year
  (2001–2025 downloaded as needed), wetlands by polygon area; adds the Noah-MP static land-cover products
  (WPS MODIS 15″/30″, LIS IGBP-NCEP, LIS UMD, USGS). Findings, captions and caveats:
  `experiments/exp008_reference_patterns/FINDINGS.md`; figures / tables exported to the paper repo (exp008).
- Headlines: Colombia's páramo belt has almost no training points (14 GLanCE points at 4000–4500 m); 51 % of
  Peru's bofedal area is in polygons smaller than one MODIS pixel and ≤ 0.1 % of it is "wetland" in any gridded
  product; the WRF/Noah-MP default land use puts 54–62 % of national pasture points in forest; MODIS herbaceous
  'no change' points keep one class only 45–75 % of the time.

## 2026-11-20 — exp007_modis_c6_andes: MODIS C6 IGBP rebuilt for the Andes ≥ 1500 m (diagnostic)
- Purpose: understand how MCD12Q1 is built and which patterns / problems it shows in the Andes — not to reach
  100 % agreement. Method and every deviation from Sulla-Menashe et al. (2019): `experiments/exp007_modis_c6_andes/
  experiment.yaml`. Reviewed by ecohydrology-reviewer (2026-11-20); its caveats are below.
- LCCS → IGBP rules (not printed in the paper) read from the official product: 47/47 combinations, 100 % of pixels.
- Rebuild vs official IGBP 2016–2020: 0.65 pixel agreement (official vs itself: 0.96 year-to-year, 0.92 over 4 years,
  so the gap is methodological, not noise). Variants: tree-cover prior (partly circular) 0.66; training labels with
  VCF-defined open / sparse trees 0.64.
- Patterns:
  1. Grassland vs savanna in the Andes is mostly a tree-cover threshold effect: with VCF-defined tree classes,
     savanna goes 0 % → 17 % of the zone (official 11 %) and grassland 48 % → 29 % (official 46 %).
  2. National pasture → savanna / woody savanna (official 85 %; relabelled rebuild 59 %): hedgerows and forest
     fragments put 500 m cells at 10–60 % tree cover. Colombia and Ecuador only (Peru has no pasture class).
  3. Páramo sits on that threshold: 3 % → 46 % savanna depending on the label definition (official 13 %);
     VCF reports 10–30 % "tree cover" over páramo (shrubs / rosettes / Polylepis — interpretation unverified).
  4. Puna stays IGBP grassland in every run (62–90 %); 0 % of nationally mapped wetland points fall in IGBP 11
     in any map. Páramo / puna are not IGBP classes, so this is a legend limitation, not a finding about MODIS.
  5. Cloud forest is data-starved: correctly classified EBF has a median of 15 of 73 clear NBAR dates per year;
     every EBF pixel the first run mapped as barren / urban had 0 clear dates (fixed: uninformative HMM years).
- Caveats (required): national maps are 1:100k models, not truth (Peru's two ecosystem maps agree at ~81 %);
  shares are of GLanCE points, not area, and the points are not a probability sample (mostly MapBiomas-derived);
  training labels are a GLanCE → LCCS translation (VCF for missing cover fractions), CV is global; per-class
  recall is low for sparse trees (4 %), open trees (19 %), herbaceous wetland (17 %), snow (2/27); no urban prior
  (rebuilt urban 3 % vs 0.6 %); 500 m cells are larger than most bofedales and Polylepis patches (bofedales: own
  experiment later). The rebuilt map is a diagnostic, not fit for use.
- For the FM / fine-tuning experiments: (a) do not inherit IGBP grassland / savanna as labels in the Andes;
  (b) tree-cover thresholds split páramo and pasture arbitrarily — prefer national ecosystem labels;
  (c) single-year optical features fail on cloud-forest slopes (multi-year composites or SAR).

## 2026-11-20 — exp006_glance_andes: fixes after ecohydrology review
- Override precedence table (coarse ecosystem polygons never overwrite more specific land cover), structure kept
  in `grp_struct`, 'Áreas de no bosque amazónico' → own group, Polylepis / quenoal flag, Grassland-only tables.
- Peru GLanCE Grassland by elevation (points, not area): below ~3000 m mostly matorral (26–46 %), agriculture
  (9–32 %) and deforested Amazon land (14–47 %); 3500–4000 m: 45 % puna, 16 % páramo / jalca; above 4000 m
  80–87 % puna. Ecuador GLanCE Grassland above 3000 m: 85–98 % páramo. GLanCE grassland is a structural class:
  it carries no ecosystem / hydrological information (not an error of GLanCE).

## 2026-11-19 — exp006_glance_andes: Peru national layers added
- New Peru data filed in `Organized_Database/Peru/LandCover_Ecosystems/`: MINAM national ecosystem map 2018
  (R.M. 440-2018), Mapa Nacional de Cobertura Vegetal 2015, national bofedal inventory 2023 (INAIGEM, 2nd ed.;
  Sentinel-1/2 2021). Peru now uses national land cover (2015) and the national ecosystem map first,
  regional maps only as gap-fill; bofedal polygons overlay as wetland where land cover is natural.
- Before → after for Peru GLanCE Grassland (n = 34,897): points without any national map 42 % → 0 %.
  Peru has one land-cover edition, so the stability test still covers only Colombia and Ecuador.
- Fixed while doing it: `puna` and `wetland` were missing from `lc_natural_groups`, so the ecosystem map could
  not correct the 2015 "pajonal andino" (mapped to puna) where MINAM 2018 says jalca / páramo (northern Peru).
- Numbers above are descriptive; interpretation still to be reviewed (ecohydrology-reviewer) before use.

## 2026-11-18 — exp005_ec_sites_dense_hier (setup, Colab)
- Frozen encoders only (no fine-tuning): can they detect páramo, flooded páramo (bofedal-like) and wetlands by
  themselves? Same sites, HLS inputs and six encoders as EXP004. Pipeline: `docs/science/frozen_fm_pipeline.md`.
- New features: sliding-window tokens every 4 px (120 m grid, 16 encoder passes; each feature still sees a 480 m
  window), PCA-64 per model/layer (`bridge_lc.features.dense`). New grouping: k-means 64 + size-weighted Ward
  tree, scored at every level 2–64 (`bridge_lc.evaluation.hierarchy`). New scoring: best single group per target
  vs the trivial F1, plus the best *specific* group (≤ 10 % of the area); targets: páramo grassland, flooded páramo,
  wet páramo, páramo land cover, humedal soil points (vs all covers and vs pajonal only), glacier and water controls.
- Verified locally: window alignment unit-tested (strides 4/8/16); stride 16 reproduces the EXP004 grid (41 625
  valid cells); full stride-4 run with TerraMind small on MPS (663 031 cells, 3 min dense, 30 s grouping).
- Run on Colab: `colab/exp005_dense_hier.ipynb`; `dense_timing.csv` gives km² per GPU-minute for server planning.
- **Pending:** six-model Colab run; results reviewed (ecohydrology-reviewer) before logging conclusions.

## 2026-11-18 — exp004_ec_sites_multi_fm (setup, Colab)
- EXP003 protocol unchanged (same patches, PCA, k, scoring) for six frozen encoders: Prithvi-EO-2.0 300M/600M-TL,
  TerraMind v1 small/base, DOFA base/large (optional: Satlas Swin-B Landsat, SSL4EO-L ResNet-50).
  `bridge_lc.models.embeddings` puts every encoder on the same 14×14 patch grid per 224-px tile (single-image
  encoders: seasons encoded separately and averaged; Prithvi 600M's 14-px patches and Swin/ResNet stages
  average-pooled). TerraMind uses its own S2-L2A statistics, the rest the HLS/Prithvi statistics.
- Verified locally (MPS): Prithvi 300M embeddings identical to EXP003 and all scores reproduced; full pipeline
  (embed → analyze → figures) run with Prithvi 300M + TerraMind small. All eight encoders build with random weights.
- Run on Colab: `colab/exp004_multi_fm_smoke.ipynb` (inputs zipped by `colab/pack_inputs.sh`, kept on Drive).
- **Pending:** the Colab run with all six models; results to be logged here.

## 2026-11-17 — exp003_ec_sites_smoke (Antisana + Zhurucay, unsupervised)
- **Data:** two rectangles drawn by Manuel (`Organized_Database/Ecuador/rectangles_landuse`; bbox of each shape).
  HLS 2023 dry (Jun–Sep) + wet (Dec 2022–Mar 2023) medians, 30 m, cached per granule (LP DAAC reads fail
  transiently, so `scripts/exp003_ec_sites_smoke.py` loads one granule at a time with retries). Clear in both
  seasons: Antisana 76 %, Zhurucay 92 %. References clipped: MAATE ecosystems, land cover 2000–2024 (all 8
  editions, labels repaired: several DBFs store UTF-8 as Latin-1), Ramsar, 2025 soil points (Antisana only).
- **Method:** frozen Prithvi-EO-2.0 300M-TL, patch tokens (16 px = 480 m, mean over the 2 frames), layers 11 and
  23 → PCA 50 → k-means k ∈ {8, 12, 16, 24}. Baseline: k-means on patch-mean spectra + NDVI (14 features).
  "Recognised" = class F1 ≥ 0.5 after mapping each cluster to its majority class (pure patches only, ≥ 60 %).
- **Result:** Prithvi recognises **1 of 24** MAATE ecosystems (herbazal del páramo, F1 0.75) and **4–5 of 11**
  land-cover classes (páramo, mosaico agropecuario, bosque nativo, área poblada, glaciar at layer 11).
  The spectral baseline does better: **4 of 24** ecosystems (+ arbustal desértico, herbazal ultrahúmedo subnival,
  bosque montano norte oriental) and 5 of 11 land-cover classes; NMI 0.28 vs 0.15.
- **Caveats:** (1) Prithvi clusters are noisy and one cluster traces cloud-gap edges → filled nodata leaks
  through attention inside each 224-px tile; (2) MAATE ecosystems differ by elevation, slope side and region
  (norte/sur, oriental/occidental), which one year of 6-band spectra cannot see, so the ceiling is low for any
  encoder; (3) 480 m patches cannot resolve small wetlands.
- **Wetlands:** none of the 181 humedal soil points fall in the Ramsar layer (only Ñucanchi Turupamba is in the
  rectangle); MAATE puts 166 of them in "herbazal del páramo". Prithvi k=8 spreads them over 5 clusters,
  mixed with pajonal → no separate wetland signal at 480 m.
- **Next:** mask cloud gaps out of attention (or pick only fully clear tiles), pixel-level features (upsampled
  tokens or decoder) instead of 480 m patches, add DEM, then the labelled fine-tune; AVIRIS/UAVSAR for Antisana.

## 2026-11-12 — exp002_fm_benchmark (setup)
- Eight encoders behind one interface (`bridge_lc.models.terratorch_fm`): Prithvi-EO-2.0 300M/600M-TL, TerraMind v1
  small/base, DOFA base/large, SatlasPretrain Swin-B (Landsat), SSL4EO-L ResNet-50. Same chips, UNet decoder, loss and
  split as EXP001; two protocols (frozen encoder, full fine-tune).
- Verified with terratorch 1.2.11: all eight build and run fit + test on fake chips with random weights.
  Non-Prithvi encoders take each seasonal frame separately (`backbone_use_temporal`, concat pooling).
- LandSegmenter checked (arXiv 2511.08156, weights on Hugging Face): external repo, CUDA only, no licence stated → not
  integrated yet.
- National land-cover / ecosystem maps for CO, EC and PE are now local (see `docs/data/reference_sources.md`).
- Pretrained weights load for the 6 HLS bands for TerraMind small/base, DOFA base and Satlas Swin-B (compared
  against random-init twins; only a minority of tensors coincide, presumably constant-initialised ones — not
  inspected). Not yet checked: SSL4EO-L, DOFA large, Prithvi 600M.
- **Benchmark set fixed by Manuel:** Prithvi, TerraMind, DOFA, OlmoEarth v1.3, THOR, SpectralEarth. The last three
  are not wired: OlmoEarth and THOR pin conflicting torch / TerraTorch versions and need Sentinel-2 chips;
  SpectralEarth needs EnMAP. Design → three input tracks on one chip grid (`docs/science/foundation_models.md`).
- Later the same day: `.venv-thor` and `.venv-olmoearth` created. **THOR** wired into FM_SPECS and smoke-tested
  (accepts the HLS bands; CPU/CUDA only because of float64; `torch.compile` off on macOS). **OlmoEarth** wrapper
  written and tested with v1.2 Tiny/Base on random Sentinel-2-shaped input (CPU and MPS). **v1.3 Base does not load**
  with olmoearth-pretrain 0.1.2.
- **Pending:** real chips (HLS composites + label decision); Sentinel-2 L2A track (OlmoEarth, and native input for
  TerraMind/THOR); OlmoEarth v1.3 via the GitHub package; SpectralEarth (EnMAP coverage check, own repo).

## 2026-10-08 — exp001_prithvi_8basins (setup)
- Pipeline built and smoke-tested on fake chips (runs A/B/C: fit + test OK on Apple MPS).
- Verified TerraTorch 1.2.11 API: `backbone_*` kwargs, native LoRA via `peft_config`, UNetDecoder,
  `expand_temporal_dimension` + Flatten/Unflatten temporal transforms for augmentation.
- Literature: LoRA ≈ full FT and transfers better; frozen probe much worse; UNet baselines are strong.
  No published Prithvi work in the Andes found.
- **Pending:** basins shapefile, label source decision.

## Template
### YYYY-MM-DD — <tag>
- **Data / split:** (synthetic | spatial blocks | holdout site X), cache built from commit …
- **Best:** val_macro_f1 = … (commit …)
- **What worked:**
- **What didn't:**
- **Ecological sanity check:** (confusions that matter for Noah-MP, e.g. páramo ↔ puna, cloud forest ↔ premontane)
- **Next / questions:**
