"""Frozen patch embeddings from several foundation models on the same HLS tiles (EXP004, EXP009).

Every model sees the same input — HLS v2, 6 bands, 2 seasonal frames, 224 px tiles — and returns, for each
requested layer, one feature vector per 16×16-pixel patch (14×14 grid per tile, 480 m at 30 m pixels), so
the unsupervised analysis of EXP003 can be repeated unchanged for every encoder.

- Prithvi-EO-2.0 is multi-temporal: both frames go in together; tokens are averaged over the frames.
- The other encoders are single-image: each frame is encoded separately, then features are averaged.
- Hierarchical encoders (Swin, ResNet) are average-pooled from their own stride onto the 16-px grid.

Normalisation is per model (``EMBED_SPECS[...]["norm"]``): Prithvi/HLS statistics, or TerraMind's own
Sentinel-2 L2A pretraining statistics. DOFA, Satlas and SSL4EO-L use the HLS statistics (as in EXP002);
their own pretraining scaling differs, so treat those two reference encoders with caution.

Requires the ``fm`` extra (torch, terratorch). Verified with terratorch 1.2.11.
"""

from __future__ import annotations

import time

import numpy as np

from bridge_lc.models.prithvi import HLS_BANDS, PRITHVI_V2_MEAN, PRITHVI_V2_STD

PATCH = 16

# kind: how outputs come back from the TerraTorch backbone
#   prithvi    list of every block, tokens (B, 1 + T·g², D) with a class token, frames together
#   terramind  list of every block, tokens (B, g², D), no class token
#   vit_cls    list at ``out_indices``, tokens (B, 1 + g², D) with a class token (DOFA)
#   chw / hwc  list at ``out_indices``, feature maps (B, C, h, w) or channels-last (B, h, w, C)
# layers: (mid, last) block for ViTs; for out_indices models, the out_indices themselves.
EMBED_SPECS: dict[str, dict] = {
    "prithvi_eo2_300_tl": {"backbone": "prithvi_eo_v2_300_tl", "kind": "prithvi", "layers": [11, 23]},
    "prithvi_eo2_600_tl": {"backbone": "prithvi_eo_v2_600_tl", "kind": "prithvi", "layers": [15, 31]},
    "terramind_v1_small": {"backbone": "terramind_v1_small", "kind": "terramind", "layers": [5, 11]},
    "terramind_v1_base": {"backbone": "terramind_v1_base", "kind": "terramind", "layers": [5, 11]},
    "dofa_base": {"backbone": "dofa_base_patch16_224", "kind": "vit_cls", "layers": [5, 11]},
    "dofa_large": {"backbone": "dofa_large_patch16_224", "kind": "vit_cls", "layers": [11, 23]},
    "satlas_swin_b_landsat": {"backbone": "satlas_swin_b_landsat_mi_ms", "kind": "hwc", "layers": [5, 7]},
    "ssl4eol_resnet50": {"backbone": "ssl4eol_resnet50_landsat_oli_sr_moco", "kind": "chw", "layers": [3, 4]},
    # THOR (EXP009): separate environment (.venv-thor, terratorch 1.2.5 + thor_terratorch_ext). HLS bands are
    # mapped by the extension to S2 Blue, Green, Red, B8A, SWIR1, SWIR2; THOR resamples the 6720 m chip to its
    # 10 m grid, so 16-px patches give a 42×42 map per tile, average-pooled to the 14×14 grid.
    "thor_v1_base": {
        "backbone": "thor_v1_base",
        "kind": "chw",
        "layers": [5, 11],
        "import": "thor_terratorch_ext",
        "build": {"ground_cover": 6720, "patch_sizes": 16, "merge_method": "mean"},
    },
}
# THOR pretraining statistics (reflectance ×10000) for S2 Blue, Green, Red, RE4 (B8A), SWIR1, SWIR2,
# copied from thor_terratorch_ext/models/backbones/thor_vit.py (THOR_NORMALIZATION_PARAMS, v0.3.0).
THOR_MEAN = np.array([1766.20, 1959.23, 2139.48, 3209.93, 2215.50, 1757.72], "float32")
THOR_STD = np.array([2645.20, 2529.49, 2591.80, 2232.74, 1716.06, 1562.23], "float32")
EMBED_SPECS["thor_v1_base"]["norm"] = "thor"
# TerraMind with Sentinel-1 (EXP009b): the HLS bands as its S2L2A modality plus Sentinel-1 RTC VV, VH (dB, the
# last two input channels) as its S1RTC modality; per-patch tokens of the two modalities are averaged
# (TerraTorch merge_method "mean"). Each modality uses TerraMind's own pretraining statistics.
EMBED_SPECS["terramind_v1_base_s1"] = {
    "backbone": "terramind_v1_base",
    "kind": "terramind",
    "layers": [5, 11],
    "s1": ["VV", "VH"],
}
for _name, _spec in EMBED_SPECS.items():
    _spec.setdefault("norm", "terramind" if _spec["kind"] == "terramind" else "prithvi")

DEFAULT_MODELS = [
    "prithvi_eo2_300_tl",
    "prithvi_eo2_600_tl",
    "terramind_v1_small",
    "terramind_v1_base",
    "dofa_base",
    "dofa_large",
]


def norm_stats(name: str, bands: list[str] = HLS_BANDS) -> tuple[np.ndarray, np.ndarray]:
    """Per-band mean and std (reflectance ×10000) used to standardise the input of ``name``."""
    if EMBED_SPECS[name]["norm"] == "thor":
        return THOR_MEAN.copy(), THOR_STD.copy()
    if EMBED_SPECS[name]["norm"] == "terramind":
        from terratorch.models.backbones.terramind.model.terramind_register import (
            PRETRAINED_BANDS,
            v1_pretraining_mean,
            v1_pretraining_std,
        )

        key = "untok_sen2l2a@224"
        idx = [PRETRAINED_BANDS[key].index(b) for b in bands]
        mean = np.array(v1_pretraining_mean[key], "float32")[idx]
        std = np.array(v1_pretraining_std[key], "float32")[idx]
        if EMBED_SPECS[name].get("s1"):  # Sentinel-1 RTC statistics are in dB
            k1 = "untok_sen1rtc@224"
            i1 = [PRETRAINED_BANDS[k1].index(b) for b in EMBED_SPECS[name]["s1"]]
            mean = np.concatenate([mean, np.array(v1_pretraining_mean[k1], "float32")[i1]])
            std = np.concatenate([std, np.array(v1_pretraining_std[k1], "float32")[i1]])
        return mean, std
    idx = [HLS_BANDS.index(b) for b in bands]
    return np.array(PRITHVI_V2_MEAN, "float32")[idx], np.array(PRITHVI_V2_STD, "float32")[idx]


def to_patch_grid(t, kind: str, grid: int, n_frames: int = 1):
    """One backbone output → (B, grid, grid, D) torch tensor (frames averaged for ``prithvi``).

    Encoders whose native patch grid differs from ``grid`` (Prithvi 600M uses 14-px patches; Swin and
    ResNet stages have their own strides) are average-pooled onto it.
    """
    import torch.nn.functional as F

    B = t.shape[0]
    if kind in ("prithvi", "terramind", "vit_cls"):
        tok = t if kind == "terramind" else t[:, 1:, :]
        frames = n_frames if kind == "prithvi" else 1
        g = int(round((tok.shape[1] / frames) ** 0.5))
        if frames * g * g != tok.shape[1]:
            raise ValueError(f"{kind}: {tok.shape[1]} tokens do not form {frames} square grid(s)")
        tok = tok.reshape(B, frames, g, g, -1).mean(1)  # (B, g, g, D)
        t = tok.permute(0, 3, 1, 2)
    elif kind == "hwc":
        t = t.permute(0, 3, 1, 2)
    elif kind != "chw":
        raise ValueError(f"Unknown output kind {kind}")
    if t.shape[-1] != grid or t.shape[-2] != grid:
        if t.device.type == "mps":  # MPS only pools between divisible sizes (16 → 14 is not)
            t = t.cpu()
        t = F.adaptive_avg_pool2d(t, grid)
    return t.permute(0, 2, 3, 1)


class PatchEmbedder:
    """Frozen encoder: ``(B, C, T, H, W)`` standardised tiles → ``{layer: (B, H/16, W/16, D)}``."""

    def __init__(
        self,
        name: str,
        n_frames: int = 2,
        bands: list[str] = HLS_BANDS,
        pretrained: bool = True,
        device: str = "cpu",
    ):
        from terratorch.registry import BACKBONE_REGISTRY

        if name not in EMBED_SPECS:
            raise KeyError(f"Unknown model '{name}'. Available: {sorted(EMBED_SPECS)}")
        self.name, self.spec, self.n_frames, self.device = name, EMBED_SPECS[name], n_frames, device
        self.layers = list(self.spec["layers"])
        kind, bb = self.spec["kind"], self.spec["backbone"]
        if "import" in self.spec:  # backbones registered by an extension package (THOR)
            import importlib

            importlib.import_module(self.spec["import"])
        if kind == "prithvi":
            kw = {"num_frames": n_frames, "bands": list(bands), "coords_encoding": []}
        elif kind == "terramind":
            kw = {"modalities": ["S2L2A"], "bands": {"S2L2A": list(bands)}}
            if self.spec.get("s1"):
                kw = {
                    "modalities": ["S2L2A", "S1RTC"],
                    "bands": {"S2L2A": list(bands), "S1RTC": list(self.spec["s1"])},
                    "merge_method": "mean",
                }
        else:
            kw = {"model_bands": list(bands), "out_indices": self.layers, **self.spec.get("build", {})}
        self.model = BACKBONE_REGISTRY.build(bb, pretrained=pretrained, **kw).eval().to(device)
        for p in self.model.parameters():
            p.requires_grad = False
        self.mean, self.std = norm_stats(name, bands)

    def standardise(self, x: np.ndarray, fill: float) -> np.ndarray:
        """``(C, T, H, W)`` reflectance ×10000 → standardised; ``fill`` pixels become the band mean (0)."""
        m, s = self.mean[:, None, None, None], self.std[:, None, None, None]
        return ((np.where(x == fill, m, x) - m) / s).astype("float32")

    def prepare(self, parts: list[np.ndarray], fill: float):
        """Per-tile version of ``standardise`` for ``embed_raster`` (elementwise: same result)."""
        return lambda t: self.standardise(t, fill)

    def __call__(self, xb, amp: bool = False) -> dict:
        import torch

        B, C, T, H, W = xb.shape
        grid = H // PATCH
        kind = self.spec["kind"]
        dtype = torch.float16 if self.device.startswith("cuda") else torch.bfloat16
        with torch.no_grad(), torch.autocast(self.device.split(":")[0], dtype=dtype, enabled=amp):
            if kind == "prithvi":
                outs = self.model(xb)
                picked = {ly: outs[ly] for ly in self.layers}
            else:  # single-image encoders: frames go through as extra batch items
                xs = xb.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
                n1 = len(self.spec.get("s1", []))
                if n1:  # last channels = Sentinel-1 → TerraMind's S1RTC modality
                    xs = {"S2L2A": xs[:, :-n1], "S1RTC": xs[:, -n1:]}
                outs = self.model(xs)
                if kind == "terramind":
                    picked = {ly: outs[ly] for ly in self.layers}
                else:
                    picked = dict(zip(self.layers, outs, strict=True))
        res = {}
        for ly, t in picked.items():
            g = to_patch_grid(t.float(), kind, grid, n_frames=T)
            if kind != "prithvi":
                g = g.reshape(B, T, grid, grid, -1).mean(1)
            res[ly] = g
        return res


class OlmoEarthEmbedder:
    """Frozen OlmoEarth (EXP009): ``(B, 12, T, H, W)`` Sentinel-2 L2A ×10000 → ``{"last": (B, g, g, D)}``.

    Runs only in the OlmoEarth environment (``.venv-olmoearth``). The ``bridge_lc.models.olmoearth`` wrapper
    normalises with the package's own statistics and returns the last-layer tokens (every ``patch_size`` px,
    band-set tokens averaged, frames stacked on the channel axis); here the frames are averaged like the other
    single-image encoders and the token map is average-pooled to one feature per ``out_patch`` px (48 px at
    10 m = 480 m, the HLS patch). Missing pixels must be filled before the call (``standardise``).
    """

    kind = "olmoearth"

    def __init__(self, name: str, n_frames: int = 2, dates=None, device: str = "cpu", **spec):
        from bridge_lc.models.olmoearth import build_backbone

        self.name, self.device, self.n_frames = name, device, n_frames
        self.spec = {"model_id": "OlmoEarth-v1_2-Base", "patch_size": 8, "out_patch": 48, "s1": False} | spec
        self.layers = ["last"]
        self.model = (
            build_backbone(
                model_id=self.spec["model_id"],
                model_path=self.spec.get("model_path"),
                patch_size=self.spec["patch_size"],
                dates=dates,
                num_frames=n_frames,
                s1=bool(self.spec["s1"]),
            )
            .eval()
            .to(device)
        )
        for p in self.model.parameters():
            p.requires_grad = False

    def set_dates(self, dates) -> None:
        """Timestamps (day, month 0–11, year) per frame, e.g. per site when seasons differ by place."""
        import torch

        self.model.dates = torch.tensor(dates, dtype=torch.long, device=self.model.dates.device)

    @staticmethod
    def standardise(x: np.ndarray, fill: float) -> np.ndarray:
        """``(C, T, H, W)`` reflectance (+ S1 dB); ``fill`` → median of valid pixels (band, frame)."""
        x = x.astype("float32")
        for c in range(x.shape[0]):
            for t in range(x.shape[1]):
                bad = x[c, t] == fill
                if bad.any():
                    good = x[c, t][~bad]
                    x[c, t][bad] = np.median(good) if good.size else 0.0
        return x

    @staticmethod
    def prepare(parts: list[np.ndarray], fill: float):
        """Per-tile version of ``standardise`` for ``embed_raster``: medians from the whole image, as
        in ``standardise``, but no float copy of the image is made (Sentinel-2 at 10 m: ~8 GB per site)."""
        med = []
        for x in parts:
            for c in range(x.shape[0]):
                for t in range(x.shape[1]):
                    good = x[c, t][x[c, t] != fill]
                    med.append(float(np.median(good)) if good.size else 0.0)
        C = sum(x.shape[0] for x in parts)
        med = np.array(med, "float32").reshape(C, parts[0].shape[1], 1, 1)

        def f(t: np.ndarray) -> np.ndarray:
            return np.where(t == fill, med, t).astype("float32")

        return f

    def __call__(self, xb, amp: bool = False) -> dict:
        import torch
        import torch.nn.functional as F

        B, C, T, H, W = xb.shape
        grid = H // self.spec["out_patch"]
        with torch.no_grad():
            f = self.model(xb)[0].float()  # (B, T·D, h, w)
        f = f.reshape(B, T, -1, f.shape[-2], f.shape[-1]).mean(1)
        if f.device.type == "mps":
            f = f.cpu()
        return {"last": F.adaptive_avg_pool2d(f, grid).permute(0, 2, 3, 1)}


def embed_raster(
    model,
    x: np.ndarray,
    valid: np.ndarray,
    tile: int,
    batch_size: int,
    patch: int,
    amp=False,
    margin: int = 0,
    prep=None,
):
    """Standardised ``(C, T, H, W)`` image → ``{layer: (gh, gw, D) f16}``, valid share per patch, tiles.

    ``x`` may also be raw: a list of ``(C_i, T, H, W)`` arrays (e.g. Sentinel-2 int16 + Sentinel-1 dB) with
    ``prep`` = ``model.prepare(parts, fill)``; tiles are then cut, joined and standardised one at a time, so
    the whole image never exists as float32 (10 m sites did not fit in Colab's RAM, 2026-12-02).
    The image is padded to whole tiles (zeros = band mean after standardisation, as in EXP003/EXP004);
    ``patch`` = image pixels per output feature (16 for HLS encoders, 48 for OlmoEarth at 10 m).
    ``margin`` (outputs): tiles overlap and only their central ``tile/patch − 2·margin`` outputs are kept, so
    no kept feature sits at a tile edge with truncated context (0 = abutting tiles, EXP003–EXP005).
    """
    import torch

    parts = list(x) if isinstance(x, (list, tuple)) else [x]
    C = sum(p.shape[0] for p in parts)
    T, H, W = parts[0].shape[1:]
    g = tile // patch
    keep = g - 2 * margin
    if keep < 1:
        raise ValueError(f"margin {margin} leaves no output of a {g}-output tile")
    step = keep * patch
    nty, ntx = -(-H // step), -(-W // step)
    gh, gw = nty * keep, ntx * keep
    m = margin * patch

    def cut(a: int, b: int) -> np.ndarray:
        """Tile (a, b) of the image padded by ``m`` at top / left and with zeros beyond its end."""
        y0, x0 = a * step - m, b * step - m
        out = np.zeros((C, T, tile, tile), "float32")
        ya, yb, xa, xb = max(y0, 0), min(y0 + tile, H), max(x0, 0), min(x0 + tile, W)
        if ya < yb and xa < xb:
            t = np.concatenate([p[:, :, ya:yb, xa:xb] for p in parts]).astype("float32")
            out[:, :, ya - y0 : yb - y0, xa - x0 : xb - x0] = prep(t) if prep else t
        return out

    valid = np.pad(valid, ((0, gh * patch - H), (0, gw * patch - W)))
    tiles = [(a, b) for a in range(nty) for b in range(ntx)]
    dev = getattr(model, "device", "cpu")
    feats: dict = {}
    nb = -(-len(tiles) // batch_size)
    every = max(1, nb // 10) if nb >= 50 else 0  # long runs (OlmoEarth at 10 m) report progress
    t0 = time.time()
    for i, s in enumerate(range(0, len(tiles), batch_size)):
        if every and i and i % every == 0:
            print(f"    {s}/{len(tiles)} tiles, {time.time() - t0:.0f} s", flush=True)
        batch = tiles[s : s + batch_size]
        xb = torch.from_numpy(np.stack([cut(a, b) for a, b in batch]))
        for ly, f in model(xb.to(dev), amp=amp).items():
            f = f.cpu().numpy().astype("float16")
            if ly not in feats:
                feats[ly] = np.zeros((gh, gw, f.shape[-1]), "float16")
            for k, (a, b) in enumerate(batch):
                feats[ly][a * keep : (a + 1) * keep, b * keep : (b + 1) * keep] = f[
                    k, margin : margin + keep, margin : margin + keep
                ]
    vfrac = valid.reshape(gh, patch, gw, patch).mean(axis=(1, 3))
    return feats, vfrac, len(tiles)


def _selfcheck(names: list[str]) -> None:
    """Build each encoder with random weights and check it returns the 14×14 patch grid (no download)."""
    import torch

    x = torch.zeros(1, len(HLS_BANDS), 2, 224, 224)
    for n in names:
        out = PatchEmbedder(n, pretrained=False)(x)
        print(n, {ly: tuple(v.shape) for ly, v in out.items()}, flush=True)


if __name__ == "__main__":
    import sys

    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    _selfcheck(list(EMBED_SPECS) if arg == "all" else arg.split(","))
