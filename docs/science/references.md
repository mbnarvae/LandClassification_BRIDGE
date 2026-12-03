# References

Entries marked **TODO: verify** need full bibliographic details checked before use in any publication.

## High-mountain ecosystem classification
- **Becker, R. et al.** — High-mountain ecosystem classification pipeline(s) used as the methodological base
  for BRIDGE. **TODO: verify** — add exact title(s), year, journal, DOI.
- Josse, C. et al. (2003). *Ecological Systems of Latin America and the Caribbean: A Working Classification of
  Terrestrial Systems.* NatureServe, Arlington, VA.

## Geospatial foundation models
- Jakubik, J. et al. (2023). Foundation Models for Generalist Geospatial Artificial Intelligence. arXiv:2310.18660.
- Szwarcman, D. et al. (2024). Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation Model for Earth Observation
  Applications. arXiv:2412.02732.
- TerraTorch — fine-tuning toolkit for geospatial foundation models. https://github.com/torchgeo/terratorch
  (moved from IBM/terratorch; **TODO: verify** citation paper).
- PEFT for Prithvi-EO-2.0 (LoRA ≈ full fine-tuning, better transfer; UNet > UperNet decoder). arXiv:2504.17397.
  **TODO: verify** authors/title.
- Marsocci, V. et al. (2024). PANGAEA: A Global and Inclusive Benchmark for Geospatial Foundation Models.
  arXiv:2412.04204. (UNet baselines beat frozen FMs on several tasks.) **TODO: verify** author list.
- Alpine habitat mapping with Prithvi-EO-2.0 / Clay vs UNet (Gesäuse NP, Austria). arXiv:2511.00073.
  **TODO: verify** authors/title.
- Liu, C., Huang, W. & Zhu, X. X. (2025). LandSegmenter: Towards a Flexible Foundation Model for Land Use and Land
  Cover Mapping. arXiv:2511.08156. Code: https://github.com/zhu-xlab/LandSegmenter. **TODO: verify** journal
  details (ISPRS JPRS 2026, as cited in the repo README) and the code/weights licence (none stated).
- TerraMind, DOFA, SatlasPretrain, SSL4EO-L: see `foundation_models.md`; arXiv identifiers there are marked
  **TODO: verify** until checked against the papers.

## Andean ecohydrology
- Buytaert, W. et al. (2006). Human impact on the hydrology of the Andean páramos. *Earth-Science Reviews*, 79, 53–72.
- **TODO**: cloud forest hydrology / fog interception; bofedales; puna grassland hydrology.

### Cited on the AGU 2026 poster schematic (`data/processed/poster/fig_importance_andes_final.*`)
In the Zotero library (abstracts read): `bardales-zegarra_hydrological_2026` (doi:10.1002/hyp.70566),
`davies_landsystems_2026` (doi:10.1002/esp.70296), `correa_concerted_2020` (doi:10.1002/hyp.13904),
`mosquera_ecohydrological_2024` (Polylepis vs tussock water balance), `berrones_variability_2024` (doi:10.1002/eco.2612),
`monge-salazar_ecohydrology_2022`. Not yet in Zotero — add before printing:
- Buytaert, W., Iñiguez, V. & De Bièvre, B. (2007). The effects of afforestation and cultivation on water yield in the
  Andean páramo. *Forest Ecology and Management*, 251, 22–30. doi:10.1016/j.foreco.2007.06.035 (abstract read).
- Ochoa-Tocachi, B. F. et al. (2016). *Hydrological Processes*, 30, 4074–4089 (25 páramo/jalca/puna catchments).
  **TODO: verify** title and DOI.
- Bruijnzeel, L. A., Mulligan, M. & Scatena, F. N. (2011). Hydrometeorology of tropical montane cloud forests: emerging
  patterns. *Hydrological Processes*, 25, 465–498. **TODO: verify** DOI.
- Schawe, M., Gerold, G., Bach, K. & Gradstein, S. R. (2011). Ch. 20 in Bruijnzeel, Scatena & Hamilton (eds.), *Tropical
  Montane Cloud Forests*, Cambridge UP (Bolivian Yungas; clouds block 37–62 % of sunlight). **TODO: verify** pages.
- Wilson, A. M. & Jetz, W. (2016). Remotely sensed high-resolution global cloud dynamics. *PLoS Biology*, 14, e1002415.
  doi:10.1371/journal.pbio.1002415. **TODO: verify** exact title.
- Mosquera, G. M. et al. (2015). *Catena* (peaty wetlands and runoff in Ecuadorian páramo catchments).
  doi:10.1016/j.catena.2014.10.010. **TODO: verify** title, volume, pages.
- Definitions (peatland / bofedal): Maldonado Fonkén, M. S. (2014/15), *Mires and Peat* 15, Art. 05 (**TODO: verify**
  DOI); Squeo, F. A. et al. (2006), *Rev. Chil. Hist. Nat.* 79, 245–255; Benavides, J. C., Vitt, D. H. & Cooper, D. J.
  (2023), *Plants* 12, 955, doi:10.3390/plants12040955; Joosten, H. & Clarke, D. (2002), *Wise Use of Mires and
  Peatlands* (**TODO: verify**).

## Noah-MP
- Niu, G.-Y. et al. (2011). The community Noah land surface model with multiparameterization options (Noah-MP):
  1. Model description and evaluation with local-scale measurements. *JGR Atmospheres*, 116, D12109.
- Yang, Z.-L. et al. (2011). The community Noah land surface model with multiparameterization options (Noah-MP):
  2. Evaluation over global river basins. *JGR Atmospheres*, 116, D12110.
- He, C. et al. (2023). The Community Noah-MP Land Surface Modeling System Technical Description Version 5.0.
  NCAR Technical Note.

## Data
- Claverie, M. et al. (2018). The Harmonized Landsat and Sentinel-2 surface reflectance data set.
  *Remote Sensing of Environment*, 219, 145–161.
- Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo.
- Karger, D. N. et al. (2017). Climatologies at high resolution for the earth's land surface areas (CHELSA).
  *Scientific Data*, 4, 170122.
- Abatzoglou, J. T. et al. (2018). TerraClimate. *Scientific Data*, 5, 170191.
- Funk, C. et al. (2015). The climate hazards infrared precipitation with stations (CHIRPS). *Scientific Data*, 2, 150066.
- Muñoz-Sabater, J. et al. (2021). ERA5-Land. *Earth System Science Data*, 13, 4349–4383.
- MapBiomas Amazonía / Perú / Bolivia / Ecuador / Colombia collections — https://amazonia.mapbiomas.org

## Data: global land-cover products and training data (EXP006, EXP007)
- Sulla-Menashe, D., Gray, J. M., Abercrombie, S. P., & Friedl, M. A. (2019). Hierarchical mapping of annual
  global land cover 2001 to present: The MODIS Collection 6 Land Cover product. *Remote Sensing of Environment*,
  222, 183–194. https://doi.org/10.1016/j.rse.2018.12.013 (checked against the local PDF and its supplement).
- Stanimirova, R. et al. (2023). A global land cover training dataset from 1984 to 2020. *Scientific Data*, 10,
  879. https://doi.org/10.1038/s41597-023-02798-5 (as given in the dataset README).
- Abercrombie, S. P., & Friedl, M. A. (2016). Improving the consistency of multitemporal land cover maps using a
  hidden Markov model. *IEEE Transactions on Geoscience and Remote Sensing*. TODO: verify volume / pages.
- MODIS MOD44B Vegetation Continuous Fields, Collection 6.1 (Dimiceli et al.). TODO: verify citation.
- MINAM (2018). Mapa Nacional de Ecosistemas del Perú (R.M. 440-2018-MINAM). TODO: verify formal citation.

## Data: Peru wetlands
- INAIGEM (2024). *Memoria Descriptiva del Inventario Nacional de Bofedales 2023* (2da edición). Instituto Nacional de Investigación en Glaciares y Ecosistemas de Montaña, Peru. (Citation as printed in the report's front matter; local copy in the organized database, `Inventario_bofedales_2023/docs/`.)

## Methods: validation
- Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or
  phylogenetic structure. *Ecography*, 40, 913–929.
- Ploton, P. et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological
  mapping models. *Nature Communications*, 11, 4540.

## Tooling
- Karpathy, A. (2026). autoresearch. https://github.com/karpathy/autoresearch
