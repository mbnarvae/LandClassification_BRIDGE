# Data sources

Data are **not** stored in git. This file is the registry of everything the pipeline uses.
Check every licence before redistributing derived products.

| Dataset | Use | Resolution | Access | Licence |
|---------|-----|-----------|--------|---------|
| HLS v2 (HLSL30/HLSS30) | Optical input (Prithvi native) | 30 m, 2–3 days | NASA CMR-STAC `LPCLOUD` (Earthdata login) | Open (NASA) |
| Sentinel-2 L2A | Optical input, red-edge | 10–20 m | Planetary Computer `sentinel-2-l2a` | Copernicus open |
| Sentinel-1 RTC | SAR input (EXP009b: VV, VH γ⁰ medians per season window, dB) | 10 m | Planetary Computer `sentinel-1-rtc` (no account; RTC processing by Catalyst from ESA GRD) | CC BY 4.0 (collection metadata, checked 2026-12-02); Copernicus Sentinel data terms apply to the source GRD |
| Copernicus DEM GLO-30 | Terrain | 30 m | Planetary Computer `cop-dem-glo-30` | Copernicus DEM licence |
| CHELSA v2.1 | Climate normals | ~1 km | chelsa-climate.org | CC BY 4.0 |
| TerraClimate | Monthly P, PET, water balance; EXP009b season windows (precipitation 1991–2020, yearly files averaged) | ~4 km | THREDDS NetCDF subset service (`thredds.northwestknowledge.net`, `TERRACLIMATE_ALL/data/TerraClimate_ppt_<year>.nc`) | CC BY 4.0 (file metadata, 2026-12-02; earlier listed as CC0) |
| CHIRPS v2 | Precipitation | ~5 km | GEE / UCSB | Public domain |
| ERA5-Land | Meteorology / forcing | ~9 km | Copernicus CDS | Copernicus licence |
| ESA WorldCover v200 | Reference labels (coarse) | 10 m | Planetary Computer / Zenodo | CC BY 4.0 |
| MapBiomas (Amazonía, PE, BO, EC, CO) | Reference labels | 30 m | GEE / platform | CC BY-SA 4.0 |
| National ecosystem maps (EC, PE, BO) | Reference labels | varies | Ministries | **TODO** check per map |
| Glacier inventories (RGI 7, national) | Snow/ice labels | vector | GLIMS / NSIDC | **TODO** |
| Field plots (BRIDGE) | Labels + validation | points | Internal → to be published | **TODO** |
| MAATE Ecuador: ecosistemas (2013), cobertura vegetal 2000–2024, humedales Ramsar | Reference labels for EXP003 (Antisana, Zhurucay) | 1:100k vector | Local copy: `~/Documents/Analisis_NoahMP/Organized_Database/Ecuador/LandCover_Ecosystems` (UTF-8, EPSG:32717; class field names change between editions) | **TODO** check |
| Peru: MINAM Mapa Nacional de Ecosistemas 2018 (R.M. 440-2018), Mapa Nacional de Cobertura Vegetal 2015; INAIGEM Inventario Nacional de Bofedales 2023 (2nd ed., Sentinel-1/2 2021) | Reference labels for EXP006 (Peru), bofedal / wetland reference | 1:100k vector; bofedal polygons from 10 m imagery | Local: `.../Organized_Database/Peru/LandCover_Ecosystems/` (MINAM_Mapa_Nacional_Ecosistemas_2018, MINAM_cobertura_vegetal_2015, Inventario_bofedales_2023 incl. INAIGEM report in docs/) | **TODO** check |
| Soil hydrophysical properties 2025 (ACH Antisana, Alto Pita, Atacazo) | Wetland (humedal) / pajonal points: validation, not in Ramsar layer | points | Local: `.../Ecuador/soil_properties/Consolidado_2025_soil_properties.csv` | **TODO** source and terms |
| Rain gauges: IDEAM (Colombia, CNE stations), FONAG / INAMHI network (Ecuador), iMHEA catchments (Ecuador, Peru) | EXP009b: monthly precipitation climatologies that set / check the season windows (`seasons`, `season_check`) | points, monthly | Local: `.../Organized_Database/<country>/Insitu_Observations/monthly/`, coordinates in `site_coordinates.csv` | **TODO** check terms per provider |

## Local layout
```
data/
├── raw/         # untouched downloads (per source/site/date)
├── interim/     # masked, composited, reprojected
├── processed/   # analysis-ready stacks and chips (data/processed/chips/*.npz)
├── labels/      # harmonised reference labels (BRIDGE legend ids)
└── external/    # third-party maps used for comparison
```
