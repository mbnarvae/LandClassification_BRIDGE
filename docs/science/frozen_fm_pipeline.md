# Frozen foundation-model pipeline (EXP003 → EXP005)

**Question.** Do pretrained geospatial foundation models, used **frozen** (no fine-tuning, no LoRA, no regional
retraining), separate Andean ecosystems — páramo, flooded páramo / bofedales, wetlands (humedales) — on their own?
Everything here is unsupervised: references (MAATE maps, Ramsar, soil points) are used only to *score* the groups
afterwards, never to build them. A supervised track (EXP001/EXP002) is separate and not part of this claim.

## Pipeline

```mermaid
flowchart LR
  subgraph MAC["Mac (once per site set)"]
    A["refs: clip MAATE ecosystems,<br/>land cover, Ramsar, soil points"] --> B["hls: HLS 2023 dry + wet<br/>median composites (30 m)"]
    B --> Z["pack_inputs.sh<br/>→ exp003_inputs.zip"]
  end
  subgraph GPU["GPU: Colab now, server later (same command)"]
    C["embed / dense:<br/>frozen encoder → features<br/>(6 models, 2 layers)"]
  end
  subgraph ANY["CPU or GPU (Mac, Colab or server)"]
    D["group: unsupervised<br/>clusters"] --> E["score: against MAATE /<br/>soil points"] --> F["figures + summary.csv"]
  end
  Z -- "Google Drive" --> C --> D
  F --> G["review (ecohydrology-reviewer)<br/>→ experiments/LOG.md"]
```

| step | script | runs on | input → output |
|---|---|---|---|
| refs, hls | `scripts/exp003_ec_sites_smoke.py refs hls` | Mac (needs Earthdata login + local MAATE data) | site rectangles → `data/processed/exp003/<site>/{hls_2023.tif, references.gpkg}` |
| pack | `bash colab/pack_inputs.sh` | Mac | → `data/colab/exp003_inputs.zip` (upload to `MyDrive/BRIDGE_colab/`) |
| embed (EXP004) | `scripts/exp004_multi_fm_smoke.py embed` | GPU or Mac (light: 1 pass) | → `<site>/emb_<model>.npz` (one token per 480 m patch) |
| dense (EXP005) | `scripts/exp005_dense_hier_smoke.py dense` | **GPU** (16 passes per image) | → `<site>/dense_<model>.npz` (one feature per 120 m, PCA-64), `dense_timing.csv` |
| group | `… analyze` (EXP004) / `… group` (EXP005) | anywhere (seconds–minutes) | → cluster labels, `groups64_<features>.tif` (QGIS) |
| score | `… analyze` / `… score` | anywhere | → `scores.csv` / `detectability.csv`, `summary.csv` |
| figures | `… figures` | anywhere | → `figures/*.png` |

All scripts take `--inputs <EXP003 folder> --out <results folder>` and skip finished work, so the same command
runs on the Mac, on Colab (Drive paths) and on the server.

## Experiment ladder

| | encoders | features | grouping | scoring |
|---|---|---|---|---|
| EXP003 | Prithvi-EO-2.0 300M | 480 m patch tokens | k-means, k ∈ {8, 12, 16, 24} | majority mapping, classes with F1 ≥ 0.5 |
| EXP004 | + Prithvi 600M, TerraMind S/B, DOFA B/L | same | same | same (Prithvi 300M reproduces EXP003 exactly) |
| EXP005 | same six | **sliding window every 120 m** (each feature still sees a 480 m window) | **k-means 64 → Ward tree, every level 2–64** | **best single group per target** vs the trivial F1 |

Why EXP005 changes the scoring: majority mapping cannot credit a small class (a wetland is never the majority of a
cluster), and a fixed k hides the level at which a class separates. EXP005 asks, for each target, whether *one*
group of the tree matches it, at which level it first appears, and whether that beats calling everything the target.

Targets (EXP005): páramo grassland, flooded páramo (MAATE *herbazal inundable*, closest to bofedales), wet páramo
(humid + flooded), páramo land cover, wetland soil points (*humedal* vs pajonal / prado / pastos / arado, Antisana
only), and two controls that any encoder should find (glacier, water).

## What Colab is for

Colab is the rehearsal for the server, not a second Mac:

1. **Install path.** Same pinned stack as the server (`terratorch==1.2.11`, CUDA PyTorch); problems surface here first.
2. **GPU step.** The EXP005 dense step runs 16 encoder passes per image (float16 autocast on CUDA). This is the
   step that grows with area and number of models.
3. **Throughput for planning.** `dense_timing.csv` records km² per GPU-minute per model. Server budget for the
   BRIDGE basins ≈ basin area (km²) ÷ (km²/min) ÷ 60 GPU-hours per model and stride.
4. **Resumable.** Results stay on Drive; a dropped session re-runs only what is missing.

Data flow: Mac → `exp003_inputs.zip` → Drive → Colab → Drive `exp00X/` → copy back to `data/processed/exp00X/`.

## Caveats that apply to every step

- One year (2023), two seasonal composites, 6 HLS bands: no elevation, slope or region information, while MAATE
  ecosystems are partly defined by them.
- Cloud gaps are filled with the band mean before encoding; windows with < 80 % clear pixels are dropped, but
  filled pixels still reach the encoder through attention.
- Sliding windows give a 120 m grid, not 120 m resolution: each feature summarises a 480 m window.
- MAATE maps are themselves models (1:100 000), not field truth; soil points are a convenience sample.
- Normalisation: TerraMind uses its own S2-L2A statistics, the other encoders the HLS/Prithvi statistics.
