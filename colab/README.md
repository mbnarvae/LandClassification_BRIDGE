# Colab runs

Rehearsal on a Colab GPU before the server: same commands, CUDA path, timing for planning. Code comes from this
repo (cloned by the notebook); data and results live on Google Drive under `MyDrive/BRIDGE_colab/`.
The whole frozen-FM pipeline (what runs where, inputs → outputs) is in `docs/science/frozen_fm_pipeline.md`.

**One-time setup for every notebook:** on the Mac `bash colab/pack_inputs.sh`, then upload
`data/colab/exp003_inputs.zip` to Google Drive → `MyDrive/BRIDGE_colab/exp003_inputs.zip`.

## EXP009 — frozen FMs vs national maps and MODIS IGBP (official vs rebuilt), Andes 2020 (current)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mbnarvae/LandClassification_BRIDGE/blob/glance-modis/colab/exp009_fm_patterns.ipynb)

Nine frozen encoders (7 HLS encoders + THOR + OlmoEarth; SSL4EO-L dropped, three Python environments) on 2 test sites + 5 Andean
transects. 480 m stage: clusters vs national ecosystem / land-cover maps, WorldCover and MODIS IGBP (official,
run 1, run 2). 120 m stage (≥ 3000 m): fine clusters + Ward tree, profiled against every reference to decide
páramo / puna sub-classes. No Earth Engine: imagery is built on Colab from STAC (HLS: NASA CMR, Earthdata login in
Colab secrets; Sentinel-2 and WorldCover: Planetary Computer); everything is kept on Drive (`MyDrive/BRIDGE_colab/exp009/`).

1. **Mac:** `python scripts/exp009_fm_patterns.py sites`, `refs`, `fine_refs`, `pack` → upload
   `data/colab/exp009_inputs.zip` to `MyDrive/BRIDGE_colab/`.
2. **Colab secrets:** `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`.
3. **Run all** (GPU runtime). Each step skips what is on Drive; model weights download to the local disk each session (the Drive mount corrupts the Hugging Face cache).

## EXP005 — do frozen FMs detect páramo, bofedales and wetlands by themselves?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mbnarvae/LandClassification_BRIDGE/blob/colab-exp004/colab/exp005_dense_hier.ipynb)

Six frozen encoders, sliding-window features every 120 m (16 encoder passes per image: the GPU step), k-means 64 +
Ward tree, and per-target scoring (best single group vs the trivial F1) for páramo, flooded páramo (bofedal-like),
wet páramo and the humedal soil points, with glacier and water as controls. Results → `MyDrive/BRIDGE_colab/exp005/`.
Config: `experiments/exp005_ec_sites_dense_hier/experiment.yaml`; script: `scripts/exp005_dense_hier_smoke.py`.

## EXP004 — Antisana + Zhurucay, several foundation models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mbnarvae/LandClassification_BRIDGE/blob/colab-exp004/colab/exp004_multi_fm_smoke.ipynb)

EXP003 (HLS 2023 dry + wet → frozen encoder → 480 m patch embeddings → k-means vs MAATE) repeated for
Prithvi-EO-2.0 300M / 600M, TerraMind v1 small / base and DOFA base / large (optional: Satlas Swin-B Landsat,
SSL4EO-L ResNet-50). Config: `experiments/exp004_ec_sites_multi_fm/experiment.yaml`; script:
`scripts/exp004_multi_fm_smoke.py`; encoders: `src/bridge_lc/models/embeddings.py`.

1. **On the Mac** (once): `bash colab/pack_inputs.sh` → `data/colab/exp003_inputs.zip` (EXP003 HLS composites +
   clipped MAATE references for both sites + EXP003 scores).
2. **Upload** the zip to Google Drive → `MyDrive/BRIDGE_colab/exp003_inputs.zip`.
3. **Open the notebook** with the badge, *Runtime → Change runtime type → T4 GPU*, *Run all*.
   Drive asks for permission once.
4. **Results** appear in `MyDrive/BRIDGE_colab/exp004/` (`summary.csv`, `scores.csv`, `figures/`, embeddings).

Notes
- Every step skips what is already on Drive: if the session drops, run all again.
- The notebook first checks that Prithvi 300M reproduces the EXP003 scores (verified locally on MPS: identical
  embeddings and scores).
- Not included: THOR and OlmoEarth (separate environments, Sentinel-2 input), SpectralEarth (EnMAP).
- Same thing without Colab: `python scripts/exp004_multi_fm_smoke.py all` (CUDA, MPS or CPU).
