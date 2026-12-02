"""OlmoEarth (Allen Institute for AI) encoder as a TerraTorch-style backbone.

Runs only in the OlmoEarth environment (``make env-olmoearth``): the ``olmoearth-pretrain`` package pins a
torch version that conflicts with the main ``.venv``.

Input is **Sentinel-2 L2A, 12 bands at 10 m** in OlmoEarth's band order (``S2_L2A_BANDS``), as raw
reflectance ×10000, shape (B, 12, T, H, W) or (B, 12, H, W). HLS chips cannot be used: OlmoEarth groups bands
into sets that must be complete. Normalisation uses the package's own statistics, so the datamodule must
pass values through unchanged (means 0, stds 1).

Each time step is tokenised with its date; the output is one feature map (B, D·T, H/patch, W/patch),
returned four times so the UNet decoder's pyramid neck (``LearnedInterpolateToPyramidal``) can use it.

Verified 2026-11-12 with olmoearth-pretrain 0.1.2: v1.2 models load by id and run on CPU and Apple MPS.
v1.3 Base does not load with 0.1.2 (it needs a newer package from GitHub); pass ``model_path`` to a local
snapshot of ``allenai/OlmoEarth-v1_3-Base`` once the package supports it.
"""

from __future__ import annotations

from bridge_lc.models.registry import register

S2_L2A_BANDS = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12", "B01", "B09"]
# (day of month, month 0–11, year) per frame: mid dry season, mid wet season (EXP001 windows, year 2023).
DEFAULT_DATES = [[15, 6, 2023], [15, 0, 2023]]


def build_backbone(
    model_id: str = "OlmoEarth-v1_2-Base",
    model_path: str | None = None,
    pretrained: bool = True,
    patch_size: int = 8,
    dates: list[list[int]] | None = None,
    num_frames: int = 2,
    s1: bool = False,
):
    """Return an ``nn.Module`` with ``out_channels`` and ``forward(x) -> list of 4 feature maps``.

    ``s1=True`` (EXP009b): input has 14 channels, the 12 Sentinel-2 bands then Sentinel-1 VV, VH backscatter
    in dB (OlmoEarth's ``sentinel1`` modality, pretrained with it; package statistics). The output
    averages the Sentinel-2 band-set tokens and the Sentinel-1 tokens, modality by modality."""
    import numpy as np
    import torch
    from olmoearth_pretrain.data.constants import Modality
    from olmoearth_pretrain.data.normalize import Normalizer, Strategy
    from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
    from olmoearth_pretrain.model_loader import ModelID, load_model_from_id, load_model_from_path
    from torch import nn

    class OlmoEarthBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if model_path is not None:
                model = load_model_from_path(model_path, load_weights=pretrained)
            else:
                model = load_model_from_id(ModelID(model_id), load_weights=pretrained)
            self.encoder = model.encoder
            self.patch_size = patch_size
            self.num_frames = num_frames
            # The package normaliser works on numpy; it is affine per band, so recover scale and offset once.
            norm = Normalizer(Strategy.COMPUTED)
            n_bands = len(S2_L2A_BANDS)
            zero = norm.normalize(Modality.SENTINEL2_L2A, np.zeros((1, 1, 1, 1, n_bands), dtype=np.float32))
            one = norm.normalize(Modality.SENTINEL2_L2A, np.ones((1, 1, 1, 1, n_bands), dtype=np.float32))
            self.register_buffer("offset", torch.from_numpy(zero.astype(np.float32)))
            self.register_buffer("scale", torch.from_numpy((one - zero).astype(np.float32)))
            self.s1 = s1
            if s1:
                z1 = norm.normalize(Modality.SENTINEL1, np.zeros((1, 1, 1, 1, 2), dtype=np.float32))
                o1 = norm.normalize(Modality.SENTINEL1, np.ones((1, 1, 1, 1, 2), dtype=np.float32))
                self.register_buffer("offset1", torch.from_numpy(z1.astype(np.float32)))
                self.register_buffer("scale1", torch.from_numpy((o1 - z1).astype(np.float32)))
                self.n_band_sets1 = len(Modality.SENTINEL1.band_sets)
            self.register_buffer("dates", torch.tensor(dates or DEFAULT_DATES, dtype=torch.long))
            self.n_band_sets = len(Modality.SENTINEL2_L2A.band_sets)
            self.mask_value = float(MaskValue.ONLINE_ENCODER.value)
            dim = self._probe_dim()
            self.out_channels = [dim * num_frames] * 4

        def _probe_dim(self) -> int:
            with torch.no_grad():
                size = self.patch_size * 2
                c = len(S2_L2A_BANDS) + (2 if self.s1 else 0)
                feats = self._features(torch.zeros(1, c, self.num_frames, size, size))
            return feats.shape[1] // self.num_frames

        def _features(self, x):
            if x.ndim == 4:  # (B, C, H, W) → single frame
                x = x.unsqueeze(2)
            b, _, t, h, w = x.shape
            nb = len(S2_L2A_BANDS)
            img = x[:, :nb].permute(0, 3, 4, 2, 1) * self.scale + self.offset  # (B, H, W, T, C), normalised
            kw = {}
            if self.s1:
                kw = {
                    "sentinel1": x[:, nb : nb + 2].permute(0, 3, 4, 2, 1) * self.scale1 + self.offset1,
                    "sentinel1_mask": torch.full(
                        (b, h, w, t, self.n_band_sets1), self.mask_value, device=x.device
                    ),
                }
            sample = MaskedOlmoEarthSample(
                sentinel2_l2a=img,
                sentinel2_l2a_mask=torch.full(
                    (b, h, w, t, self.n_band_sets), self.mask_value, device=x.device
                ),
                timestamps=self.dates[:t].unsqueeze(0).expand(b, -1, -1).to(x.device),
                **kw,
            )
            tokens = self.encoder(sample, fast_pass=True, patch_size=self.patch_size)["tokens_and_masks"]
            feats = tokens.sentinel2_l2a.mean(dim=4)  # (B, H', W', T, D): average the band-set tokens
            if self.s1:  # average the two modalities (each first averaged over its band sets)
                feats = (feats + tokens.sentinel1.mean(dim=4)) / 2
            return feats.permute(0, 3, 4, 1, 2).flatten(1, 2)  # (B, T·D, H', W')

        def forward(self, x):
            feats = self._features(x)
            return [feats, feats, feats, feats]

    return OlmoEarthBackbone()


def register_with_terratorch() -> None:
    """Expose the wrapper to TerraTorch's ``EncoderDecoderFactory`` as backbone ``bridge_olmoearth``."""
    from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY

    if "bridge_olmoearth" not in TERRATORCH_BACKBONE_REGISTRY:

        def bridge_olmoearth(**kwargs):
            return build_backbone(**kwargs)

        TERRATORCH_BACKBONE_REGISTRY.register(bridge_olmoearth)


@register("olmoearth")
def olmoearth(
    num_classes: int,
    model_id: str = "OlmoEarth-v1_2-Base",
    model_path: str | None = None,
    pretrained: bool = True,
    patch_size: int = 8,
    num_frames: int = 2,
    strategy: str = "full_finetune",
    **_,
):
    """OlmoEarth encoder + UNet decoder.

    Input (B, 12, T, H, W): Sentinel-2 L2A reflectance ×10000, not normalised.
    """
    from terratorch.models import EncoderDecoderFactory

    register_with_terratorch()
    model = EncoderDecoderFactory().build_model(
        task="segmentation",
        backbone="bridge_olmoearth",
        backbone_model_id=model_id,
        backbone_model_path=model_path,
        backbone_pretrained=pretrained,
        backbone_patch_size=patch_size,
        backbone_num_frames=num_frames,
        necks=[{"name": "LearnedInterpolateToPyramidal"}],
        decoder="UNetDecoder",
        decoder_channels=[512, 256, 128, 64],
        head_dropout=0.1,
        num_classes=num_classes,
    )
    if strategy == "frozen_probe":
        for p in model.encoder.parameters():
            p.requires_grad = False
    elif strategy != "full_finetune":
        raise ValueError(f"Unknown strategy {strategy} (use 'full_finetune' or 'frozen_probe')")
    return model
