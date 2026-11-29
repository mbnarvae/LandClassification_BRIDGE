"""Patch-grid alignment of frozen encoder outputs (EXP004). Needs torch; skipped without it."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bridge_lc.models.embeddings import EMBED_SPECS, norm_stats, to_patch_grid  # noqa: E402


def test_prithvi_tokens_average_frames_and_drop_cls():
    B, T, g, D = 2, 2, 14, 8
    tok = torch.arange(T, dtype=torch.float32).repeat_interleave(g * g)[None, :, None].expand(B, -1, D)
    t = torch.cat([torch.full((B, 1, D), 99.0), tok], 1)  # class token first
    out = to_patch_grid(t, "prithvi", g, n_frames=T)
    assert out.shape == (B, g, g, D)
    assert torch.allclose(out, torch.full_like(out, 0.5))  # mean of frame 0 and frame 1, class token ignored


def test_14px_patches_pooled_to_16px_grid():
    t = torch.randn(1, 1 + 2 * 16 * 16, 4)  # Prithvi 600M: 224 / 14 = 16 tokens per side
    assert to_patch_grid(t, "prithvi", 14, n_frames=2).shape == (1, 14, 14, 4)


def test_channels_last_and_strided_maps():
    assert to_patch_grid(torch.randn(3, 7, 7, 5), "hwc", 14).shape == (3, 14, 14, 5)
    assert to_patch_grid(torch.randn(3, 5, 28, 28), "chw", 14).shape == (3, 14, 14, 5)


def test_vit_cls_token_count_checked():
    with pytest.raises(ValueError):
        to_patch_grid(torch.randn(1, 1 + 10, 4), "vit_cls", 14)


def test_prithvi_norm_stats_match_hls_bands():
    mean, std = norm_stats("prithvi_eo2_300_tl")
    assert mean.shape == std.shape == (6,) and np.all(std > 0)
    assert all(spec["norm"] in ("prithvi", "terramind", "thor") for spec in EMBED_SPECS.values())


def test_thor_norm_stats_are_hls_sized():
    mean, std = norm_stats("thor_v1_base")
    assert mean.shape == std.shape == (6,) and np.all(std > 0) and mean.max() < 10000


def test_embed_raster_pads_to_tiles_and_places_patches():
    from bridge_lc.models.embeddings import embed_raster

    class Fake:  # one feature per 16-px patch = the patch mean of channel 0
        device = "cpu"

        def __call__(self, xb, amp=False):
            B, C, T, H, W = xb.shape
            m = xb[:, 0, 0].reshape(B, H // 16, 16, W // 16, 16).mean((2, 4))
            return {"last": m[..., None]}

    x = np.zeros((1, 1, 40, 70), "float32")
    x[0, 0, 16:32, 48:64] = 1.0  # patch (1, 3)
    valid = np.ones((40, 70), bool)
    feats, vfrac, n = embed_raster(Fake(), x, valid, tile=32, batch_size=3, patch=16)
    assert feats["last"].shape == (4, 6, 1) and vfrac.shape == (4, 6) and n == 2 * 3
    assert feats["last"][1, 3, 0] == 1 and feats["last"].sum() == 1
    assert vfrac[0, 0] == 1 and vfrac[3, 0] == 0  # padded rows have no valid pixels


def test_embed_raster_margin_same_patches_no_edge_outputs():
    from bridge_lc.models.embeddings import embed_raster

    class Fake:  # patch mean of channel 0, plus a flag on the tile-border outputs
        device = "cpu"

        def __call__(self, xb, amp=False):
            B, C, T, H, W = xb.shape
            m = xb[:, 0, 0].reshape(B, H // 16, 16, W // 16, 16).mean((2, 4))
            edge = np.zeros_like(m)
            edge[:, [0, -1], :] = 1
            edge[:, :, [0, -1]] = 1
            import torch

            return {"last": torch.stack([m, torch.as_tensor(edge)], -1)}

    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 1, 100, 130)).astype("float32")
    valid = np.ones((100, 130), bool)
    f0, _, _ = embed_raster(Fake(), x, valid, tile=96, batch_size=4, patch=16)
    f1, v1, n1 = embed_raster(Fake(), x, valid, tile=96, batch_size=4, patch=16, margin=1)
    h, w = 100 // 16, 130 // 16
    np.testing.assert_allclose(f1["last"][:h, :w, 0], f0["last"][:h, :w, 0], atol=1e-3)
    assert f1["last"][:h, :w, 1].max() == 0 and f0["last"][:h, :w, 1].max() == 1
    assert v1[:h, :w].min() == 1
